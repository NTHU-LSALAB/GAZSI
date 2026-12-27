/*
 * The dispatching thread itself, under every combination of GAZSI_BATCH_OVERLAP,
 * GAZSI_SPIN_WAIT and GAZSI_WAIT_RULE. Runs simple_inference_reader() of main.c and the batch
 * code of inference/tensorrt.cu on a simulated GPU and clock, with the real request queue;
 * simulated clients send the next request some time after they got the last response.
 * dispatch.inc is cut by the Makefile. No GPU, no root. SPDX-License-Identifier: BSD-3-Clause
 *
 * make dispatchtest NVCC=<cuda>/bin/nvcc
 */
#include <cmath>
#include <cstdlib>
#include <sys/prctl.h>
#include "sim_gpu.h"
#include "wait_policy.h"
#include "wait_best.h"

/* ---- what the thread uses of the rest of the server ---- */
static struct inference_ring_buffer ring, *g_inference_ring_buf = &ring;
static TensorRT_Context model;
static TensorRT_Model_t *tensorrt_model = (TensorRT_Model_t *)&model;
static uint64_t network_lead_ns = 300000, network_due_ns, network_look_until_ns, batch_time_ns[BATCH_MAX_SIZE + 1];
static struct gazsi_arrivals arrivals;
static struct gazsi_stage_trace *g_stage_trace;
static bool inference_reader_running, force_quit, dataplane_quiesce_enabled;
static bool g_packet_only, g_wait_conn, g_spin_wait, g_overlap;
static int g_fixed_batch, g_fixed_max_wait_us = -1, g_batch_trace, g_cuda_id;
static uint32_t claimed_count;
#define DOCA_GPUNETIO_VOLATILE(x) (x)
#define DOCA_LOG_INFO(...) do { if (0) printf(__VA_ARGS__); } while (0)
#define DOCA_LOG_WARN(...) CHECK(false, __VA_ARGS__)
#define DOCA_LOG_ERR(...) CHECK(false, __VA_ARGS__)
#define DOCA_ERROR_INVALID_VALUE 1
static uint64_t get_timestamp_ns() { return clock_ns; }
static void rte_delay_us_sleep(unsigned us) { usleep(us); }
static int resume_dataplane_after_batch() { return 0; }
extern "C" {
struct inference_payload_plane *get_payload_plane_device() { return (struct inference_payload_plane *)1; }
void get_host_staging_totals(uint64_t *, uint64_t *, uint64_t *) {}
int gazsi_launch_static_response(struct inference_ring_buffer *, struct inference_payload_plane *, const struct gazsi_batch_item *, int, void *) { return -1; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaHostAlloc(void **p, size_t n, unsigned) { *p = calloc(1, n); return cudaSuccess; }
cudaError_t cudaHostGetDevicePointer(void **d, void *h, unsigned) { *d = h; return cudaSuccess; }
cudaError_t cudaFreeHost(void *p) { free(p); return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *, unsigned) { return cudaErrorUnknown; }
}

/* ---- clients and network kernels ---- */
struct client { uint64_t due_ns; int slot; }; /* next request reaches the NIC; slot -1 = none in the server */
static std::vector<client> clients;
static std::vector<int> free_slots;
struct late_push { uint64_t at_ns; int slot; }; /* RX counts a request just before it queues it */
static std::vector<late_push> pushes;
static uint64_t next_ns;
static uint64_t rx_gap_ns, rx_free_ns; /* RX takes the requests one after the other, 0 = at once */
static long answered, wanted;
static uint64_t slept_serving_ns; /* without the shutdown */

static void network()
{
	bool rx = clock_ns >= network_due_ns || clock_ns < network_look_until_ns;
	if (rx) ring.rx_leave = 0; /* the main loop starts a slice */
	else CHECK(ring.rx_leave || network_look_until_ns, "a batch runs and the RX slice was not told to leave");
	if (clock_ns < next_ns)
		return;
	next_ns = UINT64_MAX;
	for (size_t i = 0; i < pushes.size(); )
		if (pushes[i].at_ns <= clock_ns) {
			cpu_iq_push(&ring.request_queue, pushes[i].slot);
			pushes.erase(pushes.begin() + i);
		} else {
			next_ns = std::min(next_ns, pushes[i++].at_ns);
		}
	for (size_t i = 0; i < clients.size(); i++) {
		client &c = clients[i];
		if (c.slot >= 0)
			continue;
		if (c.due_ns > clock_ns || !rx) {
			next_ns = std::min(next_ns, std::max(c.due_ns, clock_ns + 1000));
			continue;
		}
		if (rx_gap_ns && clock_ns < rx_free_ns) {
			next_ns = std::min(next_ns, rx_free_ns);
			continue;
		}
		rx_free_ns = clock_ns + rx_gap_ns / 2 + rnd(rx_gap_ns);
		c.slot = free_slots.back(); free_slots.pop_back();
		struct inference_ring_slot &s = ring.slots[c.slot];
		CHECK(s.ready == UVM_STATUS_FREE, "slot given twice");
		s.tcp_src_port = i; s.record_count = 1; s.len = 10; s.directory[0].offset = 0; s.directory[0].length = 10;
		s.ready = UVM_STATUS_PARAM_READY;
		ring.pending_count = ring.pending_count + 1;
		pushes.push_back({clock_ns + rnd(1500), c.slot});
		next_ns = std::min(next_ns, pushes.back().at_ns);
	}
	gazsi_arrivals_note(&arrivals, ring.pending_count, clock_ns);
}

/* ---- the rule for connections must see every batch, also one that was queued early ---- */
static struct gazsi_peers noted, sent; /* told to the rule, answered since */
static void check_noted()
{
	CHECK(noted.count == sent.count && gazsi_missing_peers(&noted, &sent) == 0, "the rule knows %d of the last %d connections", noted.count, sent.count);
}
static void note_publish(struct gazsi_wait_history *h, const struct gazsi_peers *batch, uint64_t now, long us)
{
	if (g_wait_conn) check_noted();
	noted = *batch; sent.count = 0;
	gazsi_note_publish(h, batch, now, us);
}
static uint64_t wait_budget_ns(const struct gazsi_wait_history *h, const struct gazsi_peers *now_here, int n, uint64_t now, double c0)
{
	check_noted();
	CHECK(gazsi_missing_peers(&h->last, &noted) == 0 && now_here->count == n, "history");
	return gazsi_wait_budget_ns(h, now_here, n, now, c0);
}
extern "C" int publish_inference_result(struct inference_ring_buffer *, uint32_t slot)
{
	client &c = clients[ring.slots[slot].tcp_src_port];
	uint64_t written = 0;
	for (auto &w : log_) if (w.what == "format") written = w.end;
	CHECK(ring.slots[slot].ready == UVM_STATUS_PROCESSING && c.slot == (int)slot, "slot %u is not the thread's", slot);
	CHECK(written && written <= clock_ns, "published before it was written");
	gazsi_add_peer(&sent, &ring.slots[slot]);
	ring.slots[slot].ready = UVM_STATUS_FREE; free_slots.insert(free_slots.begin(), slot);
	c.slot = -1; c.due_ns = clock_ns + 60000 + rnd(300000);
	next_ns = std::min(next_ns, c.due_ns);
	if (++answered <= wanted) slept_serving_ns = slept_ns;
	inference_reader_running = answered < wanted;
	return 0;
}

static FILE *quiet = fopen("/dev/null", "w");
#pragma push_macro("stderr")
#undef stderr
#define stderr quiet
#define gazsi_note_publish note_publish
#define gazsi_wait_budget_ns wait_budget_ns
#define gazsi_wait_claim(ring, room) (pass(100), gazsi_wait_claim(ring, room))
#include "dispatch.inc"
#pragma pop_macro("stderr")

static int set_of(const void *p) { return p == g_batch_buffers[1].d_input_ids || p == g_batch_buffers[1].d_output; }

struct result { int batches, queued, full; double awake; };
static struct result serve(int count, long requests)
{
	struct reader_thread_args args = {};
	struct result r = {};

	memset(&ring, 0, sizeof(ring)); memset(&arrivals, 0, sizeof(arrivals)); memset(g_model_ns, 0, sizeof(g_model_ns));
	memset(batch_time_ns, 0, sizeof(batch_time_ns));
	for (int i = 0; i < IQ_CAPACITY; i++) ring.request_queue.entries[i] = IQ_EMPTY;
	log_.clear(); stream_end.clear(); event_end.clear(); pushes.clear(); free_slots.clear(); clients.clear();
	noted.count = sent.count = 0;
	clock_ns = 1000000; slept_ns = 0; claimed_count = 0; answered = 0; wanted = requests; network_due_ns = network_look_until_ns = 0;
	for (int i = 0; i < INFERENCE_RING_SIZE; i++) free_slots.push_back(i);
	for (int i = 0; i < count; i++) clients.push_back({clock_ns + rnd(3000000), -1});
	g_side_stream = (cudaStream_t)2;
	for (int i = 0; i < 2; i++) {
		BatchBuffers &b = g_batch_buffers[i];
		b.d_input_ids = (void *)(intptr_t)(100 + i); b.d_output = (void *)(intptr_t)(200 + i);
		b.stream = (cudaStream_t)1; b.model_done = (cudaEvent_t)(intptr_t)(10 + i); b.input_ready = (cudaEvent_t)(intptr_t)(20 + i);
		b.initialized = b.graphs_ready = true;
		for (int n = 1; n <= 8; n++) b.graph_exec[n] = (cudaGraphExec_t)(intptr_t)(100 * i + n);
	}
	inference_reader_running = true; next_ns = 0; on_time = network;
	simple_inference_reader(&args);
	on_time = NULL;

	CHECK(answered >= requests, "%ld of %ld answered", answered, requests);
	std::vector<work> models;
	for (auto &w : log_) {
		if (w.what == "model") { models.push_back(w); r.full += w.size == 8; }
		r.queued += w.what == "tokenize" && w.set == 1;
	}
	for (size_t i = 1; i < models.size(); i++)
		CHECK(models[i].begin >= models[i - 1].end, "two models at once");
	r.batches = models.size();
	r.awake = 1.0 - (double)slept_ns / (clock_ns - 1000000);
	return r;
}

static void set_switch(const char *name, const char *value)
{
	if (value) setenv(name, value, 1); else unsetenv(name);
}

int main(void)
{
	model.contexts.emplace_back(new engine_context);
	jitter_ns = 60000;
	for (int c = 0; c < 9; c++) { /* the last one: nothing set */
		bool set = c < 8, conn = set && c & 1, overlap = !set || c & 2, spin = set && c & 4;

		set_switch("GAZSI_WAIT_RULE", !set ? NULL : conn ? "conn" : "best");
		set_switch("GAZSI_BATCH_OVERLAP", !set ? NULL : overlap ? "1" : "0");
		set_switch("GAZSI_SPIN_WAIT", !set ? NULL : spin ? "1" : "0");
		g_batch_sets = 1; g_spin_in_model = false;
		CHECK(read_switches(true, 0) == 0, "switches");
		CHECK(g_wait_conn == conn && g_overlap == overlap && g_spin_wait == spin && g_spin_in_model == spin &&
		      g_batch_sets == 1 + overlap, "switches of combination %d", c);
		printf("rule=%s overlap=%d spin=%d%s:", conn ? "conn" : "best", overlap, spin, set ? "" : " (default)");
		for (int count : {1, 2, 4, 5, 8, 12, 16, 24, 32}) {
			struct result r = serve(count, 3000);
			if (!overlap || count <= 8) CHECK(r.queued == 0, "%d clients: %d batches in the second set", count, r.queued);
			if (overlap && count >= 24) CHECK(r.queued > r.batches / 4, "%d clients: %d of %d batches in the second set", count, r.queued, r.batches);
			if (spin) CHECK(slept_serving_ns == 0, "slept in spin mode");
			else CHECK(r.awake < 0.7, "%d clients: awake %.0f%% of the time", count, 100 * r.awake);
			if (count > 1 && count <= 8) CHECK(3000.0 / r.batches > 0.97 * count, "%d clients: %.2f per batch", count, 3000.0 / r.batches);
			if (count >= 24) CHECK(r.full > r.batches * 0.9, "%d clients: %d of %d batches full", count, r.full, r.batches);
			printf(" %d:%.2f/%.0f%%", count, 3000.0 / r.batches, 100 * r.awake);
		}
		printf("\n");
	}
	/*
	 * 16 clients: the other 8 are at the NIC long before a batch ends, so every batch can be full,
	 * also if some model runs are shorter than others and the requests come in one by one.
	 */
	rx_gap_ns = 5000;
	for (uint64_t extra : {0, 6000000, 36000000}) {
		jitter_ns = 400000; extra_ns = extra;
		struct result r = serve(16, 20000);
		CHECK(r.full > r.batches * 0.995, "model of %d ms: %d of %d batches full", (int)(model_ns(8) + extra) / 1000000, r.full, r.batches);
		printf("model of %d ms, 16 clients: %d of %d batches full\n", (int)(model_ns(8) + extra) / 1000000, r.full, r.batches);
	}
	printf("%d checks, %d failures\n", checks, failures);
	return failures != 0;
}
