/*
 * GPU Packet Processing - POST /inference
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * The body is JSON, {"prompt": "..."}, when its first character is '{', and the
 * prompt itself otherwise. Runs where the packet is: no byte of it reaches the host.
 */

#ifndef GAZSI_HTTP_POST_CUH
#define GAZSI_HTTP_POST_CUH

#define POST_REQUEST_MAX 4095 /* head and body */
#define POST_PROMPT_MAX  800
#define PROMPT_USED_MAX  511  /* the rest is ignored; the same for GET */

/* Counts every byte, keeps those that fit */
struct post_text {
	char *bytes;
	int len, max;
};

static __device__ void post_put(struct post_text *t, int c)
{
	if (t->len < t->max)
		t->bytes[t->len] = (char)c;
	t->len++;
}

static __device__ const char *post_skip_space(const char *p, const char *end)
{
	while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n'))
		p++;
	return p;
}

/* name is in lower case */
static __device__ bool post_is_header(const char *p, const char *end, const char *name)
{
	for (; *name; p++, name++)
		if (p >= end || (*p >= 'A' && *p <= 'Z' ? *p + 32 : *p) != *name)
			return false;
	return true;
}

static __device__ int post_hex4(const char *p, const char *end)
{
	int value = 0;

	if (end - p < 4)
		return -1;
	for (int i = 0; i < 4; i++) {
		char c = p[i];
		int digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 :
			    c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
		if (digit < 0)
			return -1;
		value = value * 16 + digit;
	}
	return value;
}

static __device__ void post_put_utf8(struct post_text *t, int c)
{
	if (c < 0x80) {
		post_put(t, c);
		return;
	}
	if (c < 0x800) {
		post_put(t, 0xC0 | c >> 6);
	} else {
		if (c < 0x10000) {
			post_put(t, 0xE0 | c >> 12);
		} else {
			post_put(t, 0xF0 | c >> 18);
			post_put(t, 0x80 | (c >> 12 & 0x3F));
		}
		post_put(t, 0x80 | (c >> 6 & 0x3F));
	}
	post_put(t, 0x80 | (c & 0x3F));
}

/* p is at the opening quote. Returns the position after the closing one, or nullptr */
static __device__ const char *post_json_string(const char *p, const char *end, struct post_text *out)
{
	out->len = 0;
	for (p++; p < end && *p != '"'; p++) {
		if ((unsigned char)*p < 0x20)
			return nullptr;
		if (*p != '\\') {
			post_put(out, *p);
			continue;
		}
		if (++p == end)
			return nullptr;
		switch (*p) {
		case '"': case '\\': case '/': post_put(out, *p); continue;
		case 'b': post_put(out, '\b'); continue;
		case 'f': post_put(out, '\f'); continue;
		case 'n': post_put(out, '\n'); continue;
		case 'r': post_put(out, '\r'); continue;
		case 't': post_put(out, '\t'); continue;
		case 'u': break;
		default: return nullptr;
		}
		int c = post_hex4(p + 1, end);
		if (c <= 0 || (c >= 0xDC00 && c < 0xE000))
			return nullptr;
		p += 4;
		if (c >= 0xD800 && c < 0xDC00) { /* the other half must follow */
			int low = end - p > 6 && p[1] == '\\' && p[2] == 'u' ? post_hex4(p + 3, end) : -1;
			if (low < 0xDC00 || low >= 0xE000)
				return nullptr;
			c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
			p += 6;
		}
		post_put_utf8(out, c);
	}
	return p < end ? p + 1 : nullptr;
}

/* Skip a value that is not used. Returns the ',' or '}' after it, or nullptr */
static __device__ const char *post_skip_value(const char *p, const char *end)
{
	struct post_text ignored = {nullptr, 0, 0};
	const char *start = p;
	uint64_t objects = 0; /* one bit per open bracket: 1 for '{' */
	int depth = 0;

	while (p < end) {
		if (depth == 0 && (*p == ',' || *p == '}'))
			return p > start ? p : nullptr;
		if (*p == '"') {
			p = post_json_string(p, end, &ignored);
			if (!p)
				return nullptr;
			continue;
		}
		if (*p == '{' || *p == '[') {
			if (depth++ == 64)
				return nullptr;
			objects = objects << 1 | (*p == '{');
		} else if (*p == '}' || *p == ']') {
			if (depth-- == 0 || (objects & 1) != (*p == '}'))
				return nullptr;
			objects >>= 1;
		}
		p++;
	}
	return nullptr;
}

/* Take the top-level string "prompt" out of an object; p is at its '{' */
static __device__ bool post_json_prompt(const char *p, const char *end, struct post_text *prompt)
{
	const char *want = "prompt";
	char name[6];
	bool found = false;

	do {
		struct post_text key = {name, 0, 6};
		p = post_skip_space(p + 1, end);
		if (p == end || *p != '"' || !(p = post_json_string(p, end, &key)))
			return false;
		p = post_skip_space(p, end);
		if (p == end || *p != ':')
			return false;
		p = post_skip_space(p + 1, end);
		bool is_prompt = key.len == 6;
		for (int i = 0; i < 6 && is_prompt; i++)
			is_prompt = name[i] == want[i];
		if (is_prompt) {
			if (found || p == end || *p != '"')
				return false;
			p = post_json_string(p, end, prompt);
			found = true;
		} else {
			p = post_skip_value(p, end);
		}
		if (!p)
			return false;
		p = post_skip_space(p, end);
	} while (p < end && *p == ',');

	return found && p < end && *p == '}' && post_skip_space(p + 1, end) == end;
}

/* Content-Length, or -411 when there is none and -400 when it is malformed */
static __device__ int post_content_length(const char *p, const char *end)
{
	int length = -411;

	for (; p + 1 < end; p++) {
		if (p[0] != '\r' || p[1] != '\n')
			continue;
		if (post_is_header(p + 2, end, "transfer-encoding:"))
			return -411;
		if (!post_is_header(p + 2, end, "content-length:"))
			continue;
		if (length >= 0)
			return -400;
		p += 2 + 15;
		while (*p == ' ' || *p == '\t')
			p++;
		const char *digits = p;
		for (length = 0; *p >= '0' && *p <= '9'; p++)
			length = length > POST_REQUEST_MAX ? length : length * 10 + (*p - '0');
		if (p == digits)
			return -400;
		while (*p == ' ' || *p == '\t')
			p++;
		if (*p != '\r')
			return -400;
		p--;
	}
	return length;
}

/*
 * Put the prompt in out, which holds POST_PROMPT_MAX bytes and a terminator. Returns
 * its length, 0 while part of the request is missing, or minus the HTTP status to answer.
 */
static __device__ int parse_post(const char *buf, int len, char *out)
{
	const char *end = buf + len, *body = buf;
	const char *want = "POST /inference ";
	struct post_text prompt = {out, 0, POST_PROMPT_MAX};

	while (body + 4 <= end && !(body[0] == '\r' && body[1] == '\n' && body[2] == '\r' && body[3] == '\n'))
		body++;
	if (body + 4 > end)
		return len >= POST_REQUEST_MAX ? -413 : 0;
	body += 4;
	for (int i = 0; i < 16; i++)
		if (buf[i] != want[i])
			return -404;

	int length = post_content_length(buf, body - 2);
	if (length < 0)
		return length;
	if (body - buf + length > POST_REQUEST_MAX)
		return -413;
	if (end - body < length)
		return 0;
	if (end - body > length)
		return -400;

	const char *first = post_skip_space(body, end);
	if (first == end)
		return -400;
	if (*first != '{') {
		for (const char *p = body; p < end; p++)
			post_put(&prompt, *p);
	} else if (!post_json_prompt(first, end, &prompt)) {
		return -400;
	}
	if (prompt.len > POST_PROMPT_MAX)
		return -413;
	for (int i = 0; i < prompt.len; i++)
		if (out[i] == '\0')
			return -400;
	if (prompt.len == 0)
		return -400;
	if (prompt.len > PROMPT_USED_MAX)
		prompt.len = PROMPT_USED_MAX;
	out[prompt.len] = '\0';
	return prompt.len;
}

#endif /* GAZSI_HTTP_POST_CUH */
