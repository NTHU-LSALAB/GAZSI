/*
 * JSON bodies of responses: escaping of "input", ordinary text unchanged, long text
 * shortened, tokens copied as stored; GET text of any length, cut anywhere. Runs the real
 * code of inference/gpu_pipeline.cu and kernels/ on the CPU; response_body.inc is cut from
 * it by the Makefile. No GPU, no root.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * make bodytest NVCC=<cuda>/bin/nvcc [TABLE=<GPT-2 decode table>]
 */
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <setjmp.h>
#include <ucontext.h>
#include <cuda_runtime.h>
#include "ring_buffer.h"
#include "gpu_pipeline.h"
#include "../kernels/http_post.cuh"

using std::isinf;
using std::isnan;
using std::signbit;
static struct { unsigned x; } threadIdx, blockIdx, blockDim = {32};
#undef __shared__
#define __shared__ static
#undef __constant__
#define __constant__

/* Every thread of a block is a fiber. All get to a barrier before one goes on, first to last
 * or last to first. The fibers stay: setjmp changes between them without a system call. */
#define THREADS 64
static jmp_buf scheduler, fiber[THREADS];
static ucontext_t start_of[THREADS], here;
static char stacks[THREADS][64 << 10];
static bool done[THREADS];
static void (*kernel)(void *);
static void *kernel_args;
static void leave_to_scheduler() { if (!_setjmp(fiber[threadIdx.x])) _longjmp(scheduler, 1); }
static void __syncthreads() { leave_to_scheduler(); }
static void thread_main() { for (;;) { leave_to_scheduler(); kernel(kernel_args); done[threadIdx.x] = true; } }
static void resume(unsigned t) { threadIdx.x = t; if (!_setjmp(scheduler)) _longjmp(fiber[t], 1); }

template <typename F> static void every_thread(unsigned threads, F f)
{
	static bool started, backwards;

	for (unsigned t = 0; !started && t < THREADS; t++) {
		getcontext(&start_of[t]);
		start_of[t].uc_stack.ss_sp = stacks[t]; start_of[t].uc_stack.ss_size = sizeof(stacks[t]);
		makecontext(&start_of[t], thread_main, 0);
		threadIdx.x = t;
		if (!_setjmp(scheduler)) swapcontext(&here, &start_of[t]);
	}
	started = true; backwards = !backwards;
	kernel = [](void *p) { (*(F *)p)(); }; kernel_args = &f; blockDim.x = threads;
	std::fill(done, done + THREADS, false);
	for (bool more = true; more;) {
		more = false;
		for (unsigned i = 0; i < threads; i++) {
			unsigned t = backwards ? threads - 1 - i : i;
			if (!done[t]) { resume(t); more |= !done[t]; }
		}
	}
	threadIdx.x = 0;
}
#include "response_body.inc"

static int checks, failures;
#define CHECK(ok, ...) do { checks++; if (!(ok)) { failures++; \
	printf("  FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static struct inference_ring_buffer ring;
static struct inference_payload_plane plane;
static std::vector<uint32_t> offsets = {0};
static std::string token_bytes;
static int32_t tokens = 9;
static float emb[3] = {-0.136597f, 0.25f, 12.5f};
static long elapsed = 2371;
static int batch = 1;
enum kind { BERT, GPT2, FIXED };

static std::string body(kind k, const std::string &text, int64_t id = 0)
{
	struct gazsi_batch_item it = {};
	struct inference_payload_slot *pay = &plane.slots[3];

	it.slot_index = 3; it.req_length = text.size();
	memset(pay, 'x', sizeof(*pay));
	memcpy(pay->request, text.data(), text.size());
	if (k == BERT)
		every_thread(FORMAT_THREADS, [&] { gazsi_format_kernel(&ring, &plane, &it, batch, emb, &tokens, 3, elapsed); });
	else if (k == GPT2)
		every_thread(FORMAT_THREADS, [&] { gazsi_next_token_format_kernel(&ring, &plane, &it, batch, &id, &tokens, offsets.data(),
			offsets.size() - 1, token_bytes.data(), token_bytes.size(), elapsed); });
	else
		gazsi_static_response_kernel(&ring, &plane, &it, batch);
	CHECK(!memcmp(pay->request, text.data(), text.size()), "the request was changed");
	return std::string(pay->response, ring.slots[3].directory[0].resp_length);
}
static std::string token(int64_t id)
{
	return id >= 0 && id + 1 < (int64_t)offsets.size() ? token_bytes.substr(offsets[id], offsets[id + 1] - offsets[id]) : "";
}
/* What follows the text, as the host would print it */
static std::string rest(kind k, int64_t id = 0)
{
	char s[1024];
	if (k == BERT)
		snprintf(s, sizeof(s), "\",\"tokens\":%d,\"embedding_sample\":[%.6f,%.6f,%.6f],\"inference_time_us\":%ld,\"batch_size\":%d}",
			 tokens, emb[0], emb[1], emb[2], elapsed, batch);
	else if (k == GPT2)
		snprintf(s, sizeof(s), "\",\"tokens\":%d,\"next_token_id\":%lld,\"next_token\":\"%s\",\"inference_time_us\":%ld,\"batch_size\":%d}",
			 tokens, (long long)id, token(id).c_str(), elapsed, batch);
	else
		snprintf(s, sizeof(s), "\",\"status\":\"packet_only\"}");
	return s;
}
static const std::string start = "{\"input\":\"";
static bool ends(const std::string &s, const std::string &e) { return s.size() >= e.size() && !s.compare(s.size() - e.size(), e.size(), e); }
/* The repeated text; checks everything around it */
static std::string echo(kind k, const std::string &text, int64_t id = 0)
{
	std::string b = body(k, text, id), r = rest(k, id);
	bool whole = b.size() <= GAZSI_RESPONSE_MAX && !b.compare(0, start.size(), start) && b.size() >= start.size() + r.size() && ends(b, r);
	CHECK(whole, "%zu bytes, damaged: %.60s ... %s", b.size(), b.c_str(), b.substr(b.size() > 60 ? b.size() - 60 : 0).c_str());
	return whole ? b.substr(start.size(), b.size() - start.size() - r.size()) : "";
}
static std::string unhex(const std::string &h)
{
	std::string s;
	for (size_t i = 0; h != "-" && i < h.size(); i += 2) s += (char)std::stoi(h.substr(i, 2), nullptr, 16);
	return s;
}
static std::string times(const char *s, int n) { std::string r; while (n--) r += s; return r; }
static void add_token(const std::string &t) { token_bytes += t; offsets.push_back(token_bytes.size()); }

static std::string escaped(const std::string &s)
{
	std::string r;
	char hex[8];
	for (unsigned char c : s) {
		snprintf(hex, sizeof(hex), "\\u%04x", c);
		r += c < 0x20 ? std::string(hex) : c == '"' || c == '\\' ? std::string("\\") + (char)c : std::string(1, (char)c);
	}
	return r;
}
static std::string url(const std::string &s, bool all)
{
	std::string r;
	char hex[4];
	for (unsigned char c : s) {
		snprintf(hex, sizeof(hex), "%%%02X", c);
		r += c == ' ' && !all ? "+" : isalnum(c) ? std::string(1, (char)c) : hex;
	}
	return r;
}
/* What a slot holds after this packet; the copy lets a memory checker see a read past its end */
static char *out = plane.slots[0].request;
static std::string stored(const std::string &packet, bool post)
{
	std::vector<char> p(packet.begin(), packet.end());
	int len = post ? parse_post(p.data(), p.size(), out)
		       : extract_url_param((const uint8_t *)p.data(), p.size(), out, 0, GAZSI_REQUEST_BYTES - 1);
	CHECK(len >= 0 && out[len] == 0, "length %d or no terminator", len);
	return std::string(out, len > 0 ? len : 0);
}
/* The first characters of s, as many as fit in max bytes */
static std::string whole(const std::vector<std::string> &s, size_t max)
{
	std::string r;
	for (auto &c : s) { if (r.size() + c.size() > max) break; r += c; }
	return r;
}

static void test_get(void)
{
	const std::string line = "GET /inference?d=", rest_of_head = " HTTP/1.1\r\nHost: x\r\n\r\n";
	const std::vector<std::string> sets[] = {
		{"w"}, {"\xc3\xa9"}, {"\xe4\xb8\xad"}, {"\xf0\x9f\x98\x80"}, {" "}, {"\""}, {"\n"},
		{"a", "\xc3\xa9", "\xe4\xb8\xad", " ", "\xf0\x9f\x98\x80", "\"", "\\", "%", "\x01", "\x7f"},
	};

	for (auto &set : sets)
		for (int pad = 0; pad < 12; pad++) {
			std::vector<std::string> text(pad, "a");
			std::string all;
			for (size_t i = 0, n = pad; n + set[i % set.size()].size() <= 800; i++) { text.push_back(set[i % set.size()]); n += text.back().size(); }
			for (auto &c : text) all += c;

			/* In one packet: the same as by POST, whatever the length */
			std::string part;
			for (auto &c : text) {
				part += c;
				if (part.find_first_not_of(" \n") == std::string::npos) continue; /* POST refuses these */
				std::string got = stored(line + url(part, true) + rest_of_head, false);
				std::string body = "{\"prompt\":\"" + escaped(part) + "\"}";
				CHECK(got == part.substr(0, 511), "%zu bytes: %zu kept", part.size(), got.size());
				if (body.size() < 4000)
					CHECK(got == stored("POST /inference HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body, true), "GET and POST differ, %zu bytes", part.size());
				if (part.size() > 480) for (kind k : {BERT, GPT2, FIXED}) {
					std::string want = escaped(whole(text, std::min(part.size(), (size_t)511))), e = echo(k, got);
					CHECK(e == want || (e.size() > 600 && !want.compare(0, e.size(), e)), "%zu bytes: wrong input in the response", part.size());
				}
			}
			/* Ending anywhere: the characters that arrived whole, never a part of one */
			for (bool every : {true, false}) {
				std::string packet = line + url(all, every);
				size_t bytes = 0, at = line.size(), full511 = 0; /* text bytes in the packet, where the next one ends */
				for (size_t cut = line.size() + 1; cut <= packet.size(); cut++) {
					while (bytes < all.size() && at + url(all.substr(bytes, 1), every).size() <= cut) {
						at += url(all.substr(bytes++, 1), every).size();
						if (bytes == 511) full511 = at;
					}
					std::string got = stored(packet.substr(0, cut), false);
					std::string keep = bytes >= 511 && cut > full511 ? all.substr(0, 511) : whole(text, std::min(bytes, (size_t)511));
					CHECK(got == keep, "packet of %zu bytes: %zu kept, not %zu", cut, got.size(), keep.size());
					if (got.empty()) continue;
					std::string e = echo(BERT, got), full = escaped(whole(text, std::min(got.size(), (size_t)511)));
					CHECK(e == full || (e.size() > 600 && !full.compare(0, e.size(), e)), "packet of %zu bytes: wrong input in the response", cut);
				}
			}
		}
}

/* A '%' without two hexadecimal digits is text, as for the kernel TCP baseline */
static void test_broken_escapes(void)
{
	const std::string line = "GET /inference?d=", rest_of_head = " HTTP/1.1\r\nHost: x\r\n\r\n";
	struct { const char *url, *want; } cases[] = {
		{"100%", "100%"}, {"100%+sure", "100% sure"}, {"%", "%"}, {"%%", "%%"}, {"%4", "%4"}, {"%4g", "%4g"}, {"%g4", "%g4"},
		{"%%41", "%A"}, {"%4%41", "%4A"}, {"a%2", "a%2"}, {"%zz%C3%A9", "%zz\xc3\xa9"}, {"50%25%", "50%%"}, {"5%&z=1", "5%"},
	};
	for (auto &c : cases) {
		std::string got = stored(line + c.url + rest_of_head, false);
		CHECK(got == c.want, "%s gives %s", c.url, got.c_str());
		CHECK(echo(BERT, got) == escaped(c.want), "%s: wrong input in the response", c.url);
	}

	/* Any mixture, against the decoding rule written out plainly */
	const std::string pieces[] = {"%", "%%", "%4", "%41", "%c3%a9", "%E4%B8%AD", "a", "F", "0", "+", "%G", "%2G", "=", "\"", "\\"};
	uint32_t seed = 1;
	for (int i = 0; i < 200000; i++) {
		std::string u, want;
		for (int n = (seed = seed * 1103515245 + 12345) >> 16 & 63; n >= 0; n--) u += pieces[((seed = seed * 1103515245 + 12345) >> 16) % 15];
		for (size_t k = 0; k < u.size(); k++) {
			bool escape = u[k] == '%' && k + 2 < u.size() && isxdigit(u[k + 1]) && isxdigit(u[k + 2]);
			want += escape ? (char)std::stoi(u.substr(k + 1, 2), nullptr, 16) : u[k] == '+' ? ' ' : u[k];
			if (escape) k += 2;
		}
		CHECK(stored(line + u + rest_of_head, false) == want, "%s", u.c_str());
	}
}

int main(int argc, char **argv)
{
	const std::string q = "What is the sentiment of this review";

	for (const char *t : {" good", "\\n", "\\\"", "\\\\", "\\u00c3\\u0082", ""}) add_token(t);
	add_token(times("\\u00c2", 64)); /* the longest there is */

	/* The cases shared with the kernel TCP baseline */
	std::ifstream f("input_escape_cases.txt");
	int cases = 0;
	for (std::string in; f >> in;) {
		if (in[0] == '#') { std::getline(f, in); continue; }
		std::string out;
		f >> out;
		cases++;
		for (kind k : {BERT, GPT2, FIXED}) CHECK(echo(k, unhex(in)) == unhex(out), "case %d differs: %s", cases, in.c_str());
	}
	CHECK(cases > 200, "only %d cases read", cases);

	/* Ordinary text is copied, up to the longest a request keeps */
	for (int n = 1; n <= 511; n++) {
		std::string t;
		for (int i = 0; i < n; i++) t += i % 7 == 6 ? ' ' : (char)('#' + (i * 31 + n) % 57); /* no quote, no backslash */
		for (kind k : {BERT, GPT2, FIXED}) CHECK(echo(k, t) == t, "%d ordinary bytes changed", n);
	}

	/* A character cut in two by the 511 byte limit is left out, whatever its length */
	for (const char *c : {"\xc3\xa9", "\xe4\xb8\xad", "\xf0\x9f\x98\x80"})
		for (size_t w = strlen(c), have = 0; have < w; have++) {
			std::string full = std::string((511 - have) % w, 'a') + times(c, (511 - have) / w);
			CHECK(echo(BERT, full + std::string(c, have)) == full, "%zu of %zu bytes of the last character", have, w);
		}

	test_get();
	test_broken_escapes();

	/* Too long once escaped: whole characters and escapes only, as many as fit, the rest intact */
	struct { const char *in, *out; } units[] = {{"\"", "\\\""}, {"\\", "\\\\"}, {"\x01", "\\u0001"}, {"\n", "\\u000a"}, {"\"\xe4\xb8\xad", "\\\"\xe4\xb8\xad"}};
	for (int extreme = 0; extreme < 2; extreme++) {
		if (extreme) { tokens = INT_MIN; emb[0] = emb[1] = emb[2] = -1.8e19f; elapsed = LONG_MIN + 1; batch = INT_MAX; }
		for (auto &u : units)
			for (int pad = 0; pad < 6; pad++)
				for (int64_t id : {(int64_t)0, (int64_t)6, (int64_t)LLONG_MIN + 1}) for (kind k : {BERT, GPT2, FIXED}) {
					int count = (511 - pad) / strlen(u.in);
					std::string e = echo(k, std::string(pad, 'a') + times(u.in, count), id);
					std::string all = std::string(pad, 'a') + times(u.out, count);
					size_t room = GAZSI_RESPONSE_MAX - start.size() - (k == GPT2 ? rest(k, id).size() : GAZSI_JSON_REST_MAX);
					CHECK(!all.compare(0, e.size(), e) && (e == all || (e.size() <= room && e.size() + 6 > room)), "%zu bytes kept, room for %zu", e.size(), room);
					size_t tail = (e.size() - pad) % strlen(u.out);
					CHECK(tail == 0 || (strlen(u.in) > 1 && tail == 2), "cut inside a character or an escape");
				}
	}

	/* A token longer than the body: cut there, nothing behind it is touched */
	batch = 1; elapsed = 2371; tokens = 9;
	for (int n : {700, 780, 790, 800, 810, 820, 900, 1000, 3000}) {
		int64_t id = offsets.size() - 1;
		add_token(std::string(n, 't'));
		std::string b = body(GPT2, "word", id), r = rest(GPT2, id);
		const char *resp = plane.slots[3].response;
		bool fits = start.size() + r.size() <= GAZSI_RESPONSE_MAX;
		CHECK(b.size() <= GAZSI_RESPONSE_MAX && (fits ? ends(b, r) : b.size() == GAZSI_RESPONSE_MAX), "token of %d bytes: body of %zu", n, b.size());
		CHECK(resp[b.size()] == 0 && std::all_of(resp + b.size() + 1, resp + GAZSI_RESPONSE_STRIDE, [](char c) { return c == 'x'; }), "token of %d bytes: written past the end", n);
	}

	/* Every token of a real table comes out as it is stored */
	if (argc > 1) {
		std::ifstream t(argv[1], std::ios::binary);
		struct { char magic[8]; uint32_t vocab, bytes; } h = {};
		t.read((char *)&h, sizeof(h));
		offsets.assign(h.vocab + 1, 0); token_bytes.assign(h.bytes, 0);
		t.read((char *)offsets.data(), 4 * offsets.size()); t.read(&token_bytes[0], h.bytes);
		CHECK(t && h.vocab == 50257, "cannot read %s", argv[1]);
		tokens = 128; elapsed = 123456; batch = 8;
		for (uint32_t id = 0; t && id < h.vocab; id++) {
			CHECK(echo(GPT2, q, id) == q, "token %u", id);
			echo(GPT2, times("\"", 511), id);
		}
		printf("%u tokens\n", h.vocab);
	}

	printf("%d checks, %d failures\n", checks, failures);
	return failures != 0;
}
