/*
 * Two batches at a time: what runs when, who owns which request, and no waiting for a
 * full batch. Runs the real batch code of inference/tensorrt.cu and main.c on the CPU, on
 * a simulated GPU with streams and events; batch_overlap.inc is cut by the Makefile.
 * No GPU, no root. SPDX-License-Identifier: BSD-3-Clause
 *
 * make pairtest NVCC=<cuda>/bin/nvcc
 */
#include "sim_gpu.h"

/* ---- requests: numbered, each due at some time ---- */
static struct inference_ring_buffer ring, *g_inference_ring_buf = &ring;
static std::vector<uint64_t> arrival;
static size_t claimed;
static uint64_t push_ns;        /* a request is counted this long before it can be claimed */
static uint32_t never_queued;  /* counted, but not in the queue */
static size_t arrived() { return std::upper_bound(arrival.begin(), arrival.end(), clock_ns) - arrival.begin(); }
static uint32_t pending_requests(const struct inference_ring_buffer *) { return arrived() - claimed + never_queued; }
static int collect_ready_slots(struct inference_ring_buffer *, struct gazsi_batch_item *items, int most)
{
	int n = 0;
	for (; n < most && claimed < arrived() && arrival[claimed] + push_ns <= clock_ns; n++) items[n].slot_index = claimed++;
	return n;
}
static bool inference_reader_running = true, force_quit;
#define DOCA_GPUNETIO_VOLATILE(x) (x)
static uint64_t network_lead_ns = 300000, network_due_ns, network_look_until_ns, batch_time_ns[9];
static TensorRT_Context model;
static TensorRT_Model_t *tensorrt_model = (TensorRT_Model_t *)&model;
#include "batch_overlap.inc"

static int set_of(const void *p) { return p == g_batch_buffers[1].d_input_ids || p == g_batch_buffers[1].d_output; }
static void reset(int sets)
{
	log_.clear(); stream_end.clear(); event_end.clear(); arrival.clear();
	clock_ns = 1000000; claimed = 0; g_batch_sets = sets; g_side_stream = (cudaStream_t)2;
	for (int i = 0; i < 2; i++) {
		BatchBuffers &b = g_batch_buffers[i];
		b.d_input_ids = (void *)(intptr_t)(100 + i); b.d_output = (void *)(intptr_t)(200 + i);
		b.stream = (cudaStream_t)1; b.model_done = (cudaEvent_t)(intptr_t)(10 + i); b.input_ready = (cudaEvent_t)(intptr_t)(20 + i);
		b.initialized = b.graphs_ready = true;
		for (int n = 1; n <= 8; n++) b.graph_exec[n] = (cudaGraphExec_t)(intptr_t)(100 * i + n);
	}
}

#define LIGHT 1e8 /* groups of up to 7 requests, far apart */

/* The reader loop in short: claim what is there, run, publish */
static void serve(uint32_t seed, int count, double gap_ns, bool next_token)
{
	static struct gazsi_batch_item items[16];
	struct batch_pair p = {{items, items + 8}, {items, items + 8}, 0, 0, 0};
	auto rnd = [&] { return (seed = seed * 1103515245 + 12345) >> 16 & 0x7fff; };
	std::vector<int> published(count);
	uint64_t t = 2000000;

	reset(2); model.output_is_next_token = next_token;
	for (int i = 0, group = 0; i < count; i++) {
		if (rnd() % 4 == 0 || (gap_ns == LIGHT && ++group % 7 == 0)) t += gap_ns == LIGHT ? 20000000 : (uint64_t)(gap_ns * (rnd() / 8192.0));
		arrival.push_back(t);
	}
	size_t answered = 0; int overlaps = 0;
	while (answered < (size_t)count) {
		int submitted = p.next_size, size = submitted;
		if (submitted) { p.set = 1 - p.set; overlaps++; }
		else if (!(size = collect_ready_slots(&ring, p.h_items[p.set], 8))) { clock_ns += 1000; continue; }
		size_t first = log_.size(), before = claimed, waiting = arrived() - claimed;
		uint64_t started = clock_ns;
		long us = 0;
		if (!submitted) ring.batch_running = 1;
		ring.rx_leave = 0;
		int rc = infer_overlapped(&p, (inference_payload_plane *)1, size, submitted, &us);
		CHECK(rc == GAZSI_INFER_OK, "rc %d", rc);
		CHECK(ring.batch_running == (p.next_size != 0), "TX is told %u with %d queued", ring.batch_running, p.next_size);
		if (!submitted) CHECK(log_[first].begin == started, "the batch waited");
		/* Always 8, also if the model ends while the last one is counted, but not queued yet */
		CHECK(p.next_size == 0 || p.next_size == 8, "%d queued behind", p.next_size);
		CHECK(claimed == before + p.next_size, "requests claimed and not queued");
		CHECK(waiting < 8 || p.next_size > 0, "%zu waiting and none queued", waiting);
		/* A queued batch counts from the moment the end of the one before was seen */
		CHECK(us + (submitted > 0) >= (long)(model_ns(size) / 1000) && us <= (long)(model_ns(size) / 1000) + 40, "%ld us reported, the model took %ld", us, (long)(model_ns(size) / 1000));
		CHECK(ring.rx_leave == (p.next_size && batch_time_ns[p.next_size] > network_lead_ns), "RX is told %u with %d queued", ring.rx_leave, p.next_size);
		if (p.next_size) CHECK(network_due_ns == p.next_ns + (batch_time_ns[8] > network_lead_ns ? batch_time_ns[8] - network_lead_ns : 0), "network due"); /* these batches are short */
		for (int i = 0; i < size; i++) published[p.h_items[p.set][i].slot_index]++;
		answered += size;
	}
	for (int i = 0; i < count; i++) CHECK(published[i] == 1, "request %d answered %d times", i, published[i]);
	/* Order inside a batch, one model at a time, no set used by two batches at once */
	std::vector<work> last(2), models; std::vector<std::vector<work>> of(2);
	for (auto &w : log_) of[w.set].push_back(w);
	for (auto &v : of) {
		CHECK(v.size() % 3 == 0, "%zu steps", v.size());
		for (size_t i = 0; i < v.size(); i++) {
			const char *order[] = {"tokenize", "model", "format"};
			CHECK(v[i].what == order[i % 3] && (i == 0 || v[i].begin >= v[i - 1].end), "%s of a set out of order", v[i].what.c_str());
		}
	}
	for (auto &w : log_) if (w.what == "model") models.push_back(w);
	std::sort(models.begin(), models.end(), [](const work &a, const work &b) { return a.begin < b.begin; });
	int back_to_back = 0;
	for (size_t i = 1; i < models.size(); i++) {
		CHECK(models[i].begin >= models[i - 1].end, "two models at once");
		back_to_back += models[i].begin - models[i - 1].end <= 27000 + 2000; /* a late tokenizer at most */
	}
	CHECK(back_to_back >= overlaps, "%d of %d queued batches followed at once", back_to_back, overlaps);
	if (gap_ns == LIGHT) CHECK(overlaps == 0, "overlapped with 7 clients at most");
	if (gap_ns < 1000) CHECK(overlaps > 0, "never overlapped");
}

/* A count that stays too high: the reader goes on with what it has, at the latest when the model has ended */
static void miscounted(int waiting)
{
	static struct gazsi_batch_item items[16];
	struct batch_pair p = {{items, items + 8}, {items, items + 8}, 0, 0, 0};
	long us = 0;

	reset(2);
	arrival.assign(1 + waiting, clock_ns);
	collect_ready_slots(&ring, p.h_items[0], 1);
	never_queued = 8;
	CHECK(infer_overlapped(&p, (inference_payload_plane *)1, 1, 0, &us) == GAZSI_INFER_OK, "%d waiting", waiting);
	never_queued = 0;
	CHECK(p.next_size == waiting && claimed == 1 + (size_t)waiting, "%d of %d queued", p.next_size, waiting);
}

int main(void)
{
	model.contexts.emplace_back(new engine_context);

	/* Without overlap: one stream, no events, one set */
	struct gazsi_batch_item items[8];
	for (int n = 1; n <= 8; n++) {
		long us = 0;
		reset(1);
		CHECK(batch_infer_device_resident(tensorrt_model, &ring, (inference_payload_plane *)1, items, n, &us, NULL) == GAZSI_INFER_OK, "size %d", n);
		CHECK(log_.size() == 3 && log_[0].what == "tokenize" && log_[1].what == "model" && log_[2].what == "format" && log_[1].size == n &&
		      log_[1].begin == log_[0].end && event_end.empty() && stream_end.size() == 1 && us == (long)(model_ns(n) + 27000) / 1000, "size %d", n);
	}
	CHECK(batch_infer_device_resident(tensorrt_model, &ring, (inference_payload_plane *)1, items, 9, NULL, NULL) == GAZSI_INFER_ERR_BATCH, "size 9");

	for (int seed = 1; seed <= 300; seed++)
		for (double gap : {500.0, 3e5, 2e6, 1e7, 1e8}) {
			push_ns = seed % 3 * 1500;
			g_spin_wait = seed % 4 < 2;
			serve(seed, 200, gap, seed % 2);
		}
	push_ns = 0;
	for (int waiting = 0; waiting <= 7; waiting++)
		miscounted(waiting);

	/* The network is back 0.3 ms before the end, 1/32 of the batch time for a long batch */
	struct { uint64_t run_us, lead_us, off_us; } lead[] = {{0, 300, 0}, {200, 300, 0}, {300, 300, 0}, {5800, 300, 5500}, {8300, 300, 8000},
		{9600, 300, 9300}, {12800, 300, 12400}, {64000, 300, 62000}, {64000, 5000, 59000}, {64000, 0, 62000}};
	for (auto &l : lead) {
		batch_time_ns[8] = l.run_us * 1000; network_lead_ns = l.lead_us * 1000;
		CHECK(network_off_for(8) == l.off_us * 1000, "batch of %lu us, lead %lu us: off for %lu ns", l.run_us, l.lead_us, network_off_for(8));
	}
	network_lead_ns = UINT64_MAX;
	CHECK(network_off_for(8) == 0, "the network leaves although it must not");

	printf("%d checks, %d failures\n", checks, failures);
	return failures != 0;
}
