/*
 * Cases that a normal run does not reach: a GPU thread that stops half way through a queue
 * operation, a batch that fails, and switches set to 0. Runs the code of ring_buffer.cu and
 * main.c, cut out by the Makefile. No GPU, no root.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * make edgetest
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include "ring_buffer.h"
#include "gpu_pipeline.h"
#include "tensorrt.h"
#include "wait_policy.h"

static int checks, failures;
#define CHECK(ok, ...) do { checks++; if (!(ok)) { failures++; \
	printf("  FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* ---- atomics: a thread that would spin is stuck, and one may stop before it reads its entry ---- */
struct stuck {};
static bool pushing;
static std::function<void()> stopped;
namespace cuda {
enum { thread_scope_system, memory_order_relaxed, memory_order_acquire, memory_order_release, memory_order_acq_rel };
template <typename T, int> struct atomic_ref {
	T &v;
	explicit atomic_ref(T &r) : v(r) {}
	void store(T x, int) { v = x; }
	T fetch_add(T x, int) { v += x; return v - x; }
	bool compare_exchange_weak(T &was, T x, int, int) { if (v != was) { was = v; return false; } v = x; return true; }
	T load(int)
	{
		if constexpr (std::is_same_v<T, int32_t>) { /* an entry */
			if (stopped) { auto others = std::move(stopped); stopped = nullptr; others(); }
			if (pushing != (v == IQ_EMPTY)) throw stuck();
		}
		return v;
	}
};
}
#define __device__

/* ---- a batch that failed ---- */
static struct inference_ring_buffer ring, *g_inference_ring_buf = &ring;
static std::vector<uint32_t> published;
static bool force_quit;
#define DOCA_GPUNETIO_VOLATILE(x) (x)
#define DOCA_LOG_ERR(...) do { } while (0)
#define DOCA_LOG_WARN(...) do { } while (0)
int publish_inference_result(struct inference_ring_buffer *, uint32_t slot) { published.push_back(slot); return 1; }
static int resume_dataplane_after_batch() { return 0; }

static uint32_t claimed_count;
static uint64_t get_timestamp_ns() { return 1; }
#include "edge_cases.inc"

static void failed_batch(int infer_rc, const struct gazsi_batch_item *h_items, int batch_size)
{
	struct gazsi_wait_history history;
	(void)history;
	for (int once = 0; once < 1; once++) {
#include "failed_batch.inc"
	}
}

/* One thread has taken the oldest position and stops. The others take and put back `others`
 * slots meanwhile. Nobody else may get its slot, and it must find the right one. */
static void overtaken(int others, uint32_t from)
{
	static struct index_queue q;
	std::vector<bool> used(INFERENCE_RING_SIZE);
	int twice = 0, stopped_pushes = 0;

	q.head = q.tail = from;
	for (int i = 0; i < IQ_CAPACITY; i++) q.entries[i] = IQ_EMPTY;
	pushing = true;
	for (int i = 0; i < INFERENCE_RING_SIZE; i++) gpu_iq_push(&q, i);
	pushing = false;
	used[0] = true; /* the slot at the oldest position */
	stopped = [&] {
		for (int i = 0; i < others; i++) {
			int slot = gpu_iq_pop(&q);
			if (slot < 0) { CHECK(false, "no slot left after %d", i); break; }
			twice += used[slot];
			pushing = true;
			try { gpu_iq_push(&q, slot); } catch (stuck) { stopped_pushes++; }
			pushing = false;
		}
	};
	int got = -1;
	try { got = gpu_iq_pop(&q); } catch (stuck) { }
	CHECK(got == 0 && twice == 0 && stopped_pushes == 0, "%d others: got slot %d, given to another %d times, %d pushes stuck",
	      others, got, twice, stopped_pushes);
}

/* TX takes the slot as soon as it is in the queue */
static struct inference_ring_buffer *g_ring_host = &ring;
static struct doca_gpu_semaphore *g_sem_inference_cpu;
#define doca_gpu_semaphore_set_status(...) do { } while (0)
static int handed_over;
static void push_response(struct index_queue *q, int slot)
{
	handed_over++;
	CHECK(q == &ring.response_queue && ring.slots[slot].ready == UVM_STATUS_RESULT_READY, "slot %d is handed over in state %u", slot, ring.slots[slot].ready);
}
#define cpu_iq_push push_response
#include "publish.inc"
#undef cpu_iq_push

/* A slot whose records do not fit stays in the queue, where RX adds to the same tail */
static void no_room(void)
{
	struct gazsi_batch_item out[8];

	for (int i = 0; i < IQ_CAPACITY; i++) ring.request_queue.entries[i] = IQ_EMPTY;
	ring.request_queue.head = ring.request_queue.tail = 0; claimed_count = 0; published.clear();
	for (int records : {1, 4, 3, 2, 9 /* damaged */, 1}) {
		int i = ring.request_queue.tail;
		memset((void *)&ring.slots[i], 0, sizeof(ring.slots[i]));
		ring.slots[i].ready = UVM_STATUS_PARAM_READY; ring.slots[i].record_count = records; ring.slots[i].len = 40;
		for (int r = 0; r < records && r < MAX_RECORDS_PER_SLOT; r++) { ring.slots[i].directory[r].offset = 10 * r; ring.slots[i].directory[r].length = 10; }
		cpu_iq_push(&ring.request_queue, i);
	}
	CHECK(collect_ready_slots(&ring, out, 6) == 5 && ring.request_queue.head == 2, "taken up to slot %u", ring.request_queue.head);
	CHECK(ring.request_queue.tail == 6 && ring.slots[2].ready == UVM_STATUS_PARAM_READY && claimed_count == 2, "the slot that did not fit was touched");
	CHECK(collect_ready_slots(&ring, out, 2) == 0 && collect_while_waiting(&ring, out, 2) == GAZSI_WAIT_NO_ROOM, "taken without room");
	CHECK(collect_ready_slots(&ring, out, 8) == 6 && published == std::vector<uint32_t>{4}, "%zu refused", published.size());
	CHECK(ring.request_queue.head == 6 && ring.request_queue.tail == 6 && claimed_count == 6, "left over");
}

int main(void)
{
	no_room();
	ring.slots[9].ready = UVM_STATUS_PROCESSING;
	real_publish(&ring, 9);
	CHECK(handed_over == 1, "%d handed over", handed_over);
	for (int others : {0, 1, 255, 256, 257, 511, 512, 513, 1000, 1024})
		for (uint32_t from : {0u, UINT32_MAX - 300, UINT32_MAX - 100})
			overtaken(others, from);

	struct gazsi_batch_item items[4] = {};
	items[0].slot_index = 7; items[1].slot_index = 7; items[1].record_index = 1; items[2].slot_index = 9; items[3].slot_index = 3;
	for (int rc : {GAZSI_INFER_ERR_BATCH, GAZSI_INFER_ERR_FATAL}) {
		bool fatal = rc == GAZSI_INFER_ERR_FATAL;
		published.clear(); force_quit = false;
		ring.reject_queue.tail = ring.request_queue.tail = 0;
		for (auto &s : ring.slots) { s.ready = UVM_STATUS_PROCESSING; for (auto &r : s.directory) r.resp_length = 5; }
		failed_batch(rc, items, 4);
		CHECK(force_quit == fatal, "rc %d: stop %d", rc, force_quit);
		CHECK(published == (fatal ? std::vector<uint32_t>{} : std::vector<uint32_t>{7, 9, 3}), "rc %d: %zu answers", rc, published.size());
		CHECK(ring.reject_queue.tail + ring.request_queue.tail == 0, "rc %d: the CPU used a queue the GPU also fills", rc);
		CHECK(ring.slots[7].ready == UVM_STATUS_PROCESSING, "rc %d: slot released under the GPU", rc);
		CHECK((ring.slots[7].directory[1].resp_length == 0) == !fatal, "rc %d: response length", rc);
	}

	/* A slot no batch can take is answered, and nothing else is done with it */
	struct { uint32_t len, records, offset, length; int taken; } slots[] = {
		{36, 1, 0, 36, 1}, {MAX_DATA_LEN, 1, 0, MAX_DATA_LEN, 1}, {MAX_DATA_LEN + 1, 1, 0, 9, 0}, {36, MAX_RECORDS_PER_SLOT + 1, 0, 9, 0},
		{36, 1, GAZSI_REQUEST_BYTES, 1, 0}, {36, 1, 5, GAZSI_REQUEST_BYTES - 4, 0}, {36, 1, 5, UINT32_MAX, 0}};
	for (auto &t : slots) {
		struct inference_ring_slot &s = ring.slots[5];
		struct gazsi_batch_item out[8];
		memset((void *)&s, 0, sizeof(s)); published.clear(); ring.reject_queue.tail = ring.request_queue.tail = 0;
		s.ready = UVM_STATUS_PROCESSING; s.http_page_type = HTTP_GET_INFERENCE; s.len = t.len; s.record_count = t.records;
		s.directory[0].offset = t.offset; s.directory[0].length = t.length;
		CHECK(append_slot_records(&ring, 5, out) == t.taken, "len %u, %u records", t.len, t.records);
		CHECK(published == (t.taken ? std::vector<uint32_t>{} : std::vector<uint32_t>{5}), "len %u: %zu answers", t.len, published.size());
		CHECK(t.taken || (s.http_page_type == HTTP_REJECTED && s.len == 400), "refused with type %d, status %u", s.http_page_type, s.len);
		CHECK(ring.reject_queue.tail + ring.request_queue.tail == 0, "the CPU used a queue the GPU also fills");
	}

	struct { const char *name; bool (*on)(); } switches[] = {
		{"GAZSI_ENABLE_PACKING", packing}, {"GAZSI_BATCH_TRACE", batch_trace}, {"GAZSI_SLOT_TRACE", slot_trace}};
	for (auto &s : switches) {
		unsetenv(s.name); CHECK(!s.on(), "%s unset", s.name);
		setenv(s.name, "", 1); CHECK(!s.on(), "%s empty", s.name);
		setenv(s.name, "0", 1); CHECK(!s.on(), "%s=0 is on", s.name);
		setenv(s.name, "1", 1); CHECK(s.on(), "%s=1 is off", s.name);
	}
	printf("%d checks, %d failures\n", checks, failures);
	return failures != 0;
}
