/*
 * Waiting for the model, with and without batch overlap: the end of a batch must not be
 * noticed later than by spinning as long as batches of one size take about the same time,
 * and at most one sleep late when one ends early. Runs the real batch code on a simulated
 * GPU and clock. No GPU, no root. SPDX-License-Identifier: BSD-3-Clause
 *
 * make waittest NVCC=<cuda>/bin/nvcc
 */
#include "sim_gpu.h"

/* What infer_overlapped() needs from main.c */
static struct inference_ring_buffer ring, *g_inference_ring_buf = &ring;
static uint32_t waiting;
static uint32_t pending_requests(const struct inference_ring_buffer *) { return waiting; }
static int collect_ready_slots(struct inference_ring_buffer *, struct gazsi_batch_item *, int most)
{
	int n = std::min<int>(waiting, most);
	waiting -= n;
	return n;
}
static bool inference_reader_running = true, force_quit;
#define DOCA_GPUNETIO_VOLATILE(x) (x)
#define BATCH_MAX_SIZE 8
static uint64_t network_lead_ns = 300000, network_due_ns, network_look_until_ns, batch_time_ns[9];
static TensorRT_Context model;
static TensorRT_Model_t *tensorrt_model = (TensorRT_Model_t *)&model;
#include "batch_overlap.inc"
static int set_of(const void *) { return 0; }

static struct gazsi_batch_item items[16];
static struct batch_pair pair = {{items, items + 8}, {items, items + 8}, 0, 0, 0};
static bool overlap;
static uint64_t took_ns, awake_ns;

/* Runs a batch, returns how late its end was noticed: the responses follow at once */
static uint64_t batch(int size)
{
	int submitted = pair.next_size, want = gpu_error ? GAZSI_INFER_ERR_FATAL : GAZSI_INFER_OK;
	long us = 0;

	if (submitted)
		pair.set = 1 - pair.set;
	else
		log_.clear();
	uint64_t start = clock_ns;
	slept_ns = 0;
	int rc = overlap ? infer_overlapped(&pair, (inference_payload_plane *)1, size, submitted, &us)
		: batch_infer_device_resident(tensorrt_model, &ring, (inference_payload_plane *)1, items, size, &us, NULL);
	CHECK(rc == want, "rc %d", rc);
	took_ns = clock_ns - start; awake_ns = took_ns - slept_ns;
	for (size_t i = 0; rc == GAZSI_INFER_OK && i < log_.size(); i++)
		if (log_[i].what == "model") {
			uint64_t end = log_[i].end;
			log_.erase(log_.begin(), log_.begin() + i + 1);
			return log_.back().begin - end;
		}
	return 0;
}

int main(void)
{
	model.contexts.emplace_back(new engine_context);
	g_side_stream = (cudaStream_t)2;
	for (int i = 0; i < 2; i++) {
		BatchBuffers &b = g_batch_buffers[i];
		b.stream = (cudaStream_t)1; b.model_done = (cudaEvent_t)(intptr_t)(10 + i); b.input_ready = (cudaEvent_t)(intptr_t)(20 + i);
		b.initialized = b.graphs_ready = true;
		for (int n = 1; n <= 8; n++) b.graph_exec[n] = (cudaGraphExec_t)(intptr_t)(100 * i + n);
	}

	for (int with = 0; with <= 1; with++) {
		overlap = with;
		g_batch_sets = 1 + with;
		memset(g_model_ns, 0, sizeof(g_model_ns));
		for (int size = 1; size <= 8; size++) {
			batch(size);
			CHECK(slept_ns == 0, "slept without knowing the time");
			jitter_ns = 100000;
			for (int i = 0; i < 5000; i++) {
				uint64_t late = batch(size);
				CHECK(late <= 2000, "size %d: %lu ns late", size, (unsigned long)late);
				CHECK(awake_ns < 700000, "size %d: awake for %lu ns", size, (unsigned long)awake_ns);
			}
			jitter_ns = 0;
			/* One slow batch must not make the next one wait for as long */
			extra_ns = 4 * model_ns(size); batch(size); extra_ns = 0;
			uint64_t late = batch(size);
			CHECK(late <= SLEEP_STEP_US * 1000 + WAKE_NS + 2000, "size %d: %lu ns late after a slow batch", size, (unsigned long)late);
			CHECK(batch(size) <= 2000, "size %d: still late", size);
			g_spin_wait = true;
			CHECK(batch(size) <= 2000 && slept_ns == 0, "slept in spin mode");
			g_spin_wait = false;
		}
		gpu_error = cudaErrorUnknown;
		batch(3);
		CHECK(slept_ns == 0, "slept after an error");
		gpu_error = cudaSuccess;
		stream_end.clear();
	}

	/* Full batches in a row, each queued behind the one before */
	jitter_ns = 100000;
	for (int i = 0; i < 5000; i++) {
		int submitted = pair.next_size;
		waiting = 8;
		uint64_t late = batch(8);
		CHECK(pair.next_size == 8, "%d queued", pair.next_size);
		CHECK(late <= 2000, "queued batch: %lu ns late", (unsigned long)late);
		CHECK(i == 0 || submitted == 8, "%d ran", submitted);
		CHECK(awake_ns < 700000, "queued batch: awake for %lu ns", (unsigned long)awake_ns);
	}
	printf("%d checks, %d failures\n", checks, failures);
	return failures != 0;
}
