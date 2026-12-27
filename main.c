/*
 * GPU Packet Processing - Main Application
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE /* pthread_setaffinity_np, rte_cpuset_t */
#endif
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <rte_cycles.h>
#include <rte_ethdev.h>

#include "common.h"
#include "tcp/session.h"
#include "tcp/cpu_rss.h"
#include "inference/tensorrt.h"
#include "inference/ring_buffer.h"  /* Split-plane ring buffer */
#include "inference/slot_claim.h"   /* Queue-entry -> slot ownership rules */
#include "inference/gpu_pipeline.h" /* Device-resident tokenize/format kernels */
#include "inference/wait_policy.h"
#include "inference/wait_best.h"
#include "inference/stage_trace.h"  /* Per-batch stage trace, explanatory runs only */
#include <pthread.h>
#include <rte_lcore.h>
#include <sys/prctl.h>
#include <unistd.h>
#define STATS_ITEMS 1024 /* RX statistics the CPU may fall behind by, per queue */

/* Inference constants */
#define MAX_DATA_LEN         (GAZSI_REQUEST_BYTES - 1) /* Max valid request length */
#define SPIN_ITERATIONS      500

/*
 * No URL decoding here: percent-escapes and '+' are decoded by the GPU while
 * the request is still in device memory (see extract_url_param in
 * kernels/tcp_rx.cu). The CPU never sees a request byte.
 */

DOCA_LOG_REGISTER(GPUNET);

bool force_quit;
static struct doca_gpu *gpu_dev;
static struct app_gpu_cfg app_cfg = {0};
static struct doca_dev *ddev;
static uint16_t dpdk_dev_port_id;
static struct rxq_tcp_queues tcp_queues;
static struct txq_http_queues http_queues;
static struct doca_flow_port *df_port;

/* Inference ring buffer shared by the network kernels and the reader */
static struct inference_ring_buffer *g_inference_ring_buf = NULL;  /* Ring Buffer - supports concurrent requests */

/* Context Pool: concurrent inference threads, each bound to an execution context */
#define NUM_INFERENCE_THREADS 1  /* Single thread + Batching is more efficient: 1 batch inference is faster than 4 separate inferences */
static pthread_t inference_reader_threads[NUM_INFERENCE_THREADS];
static bool inference_reader_running = false;
static bool dataplane_quiesce_enabled = false;

/*
 * Requests published by the GPU and not claimed yet. Without native host atomics
 * a CPU decrement and a GPU increment of one mapped word can overwrite each
 * other, so each side has its own: the GPU only adds to ring->pending_count, the
 * reader only writes claimed_count. Both wrap; the difference does not care.
 */
static uint32_t claimed_count = 0;

static uint32_t pending_requests(const struct inference_ring_buffer *ring)
{
	return __atomic_load_n(&ring->pending_count, __ATOMIC_ACQUIRE) -
	       __atomic_load_n(&claimed_count, __ATOMIC_RELAXED);
}
static cudaStream_t rx_tcp_stream;
static cudaStream_t tx_http_server;
static uint32_t *cpu_exit_condition;
static uint32_t *gpu_exit_condition;
static pthread_mutex_t dataplane_restart_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_slot_trace = 0;           /* live TCP slot telemetry; explanatory binary only */
static struct gazsi_stage_trace *g_stage_trace = NULL; /* GAZSI_STAGE_TRACE; NULL = off */
static int g_host_staging = 0;         /* GAZSI_HOST_STAGING ablation; 0 = off */

struct reader_thread_args {
	int thread_id;
	int context_id;
};

static struct doca_pe *pe;

/* UVM inference processing */
static TensorRT_Model_t *tensorrt_model = NULL;
static int g_cuda_id = 0;  /* CUDA device ID */
/* Context Pool removes global mutex - each thread uses independent context for lock-free concurrency */

/* The main loop is the only submitter in sliced mode. No stream waits for
 * inference, and a slower RX poll cannot make us queue up extra RX work. */
/*
 * RX and TX slow the model down when they share the GPU, and a request that
 * arrives during a batch cannot start before the batch ends. So the network
 * stays off the GPU until the batch is about to finish (see network_off_for);
 * the NIC holds packets meanwhile. Responses still waiting go out at once.
 * GAZSI_NETWORK_LEAD_US sets how early it is back at least, -1 = it never leaves.
 */
static uint64_t network_lead_ns = 300000;
static uint64_t network_due_ns = 0;               /* written by the reader only; 0 without a batch */
static uint64_t network_look_until_ns = 0;        /* same; until then it stays on to time the next request */
static struct gazsi_arrivals arrivals;            /* main loop writes, reader reads */

/*
 * Reader: a batch starts. The network is back at due_ns, 0 = it never leaves, and stays
 * until look_until_ns first. An RX slice that is still running is told to leave.
 */
static void network_leave(uint64_t due_ns, uint64_t look_until_ns, uint64_t now_ns)
{
	__atomic_store_n(&network_look_until_ns, look_until_ns, __ATOMIC_RELAXED);
	__atomic_store_n(&network_due_ns, due_ns, __ATOMIC_SEQ_CST);
	if (now_ns < due_ns && now_ns >= look_until_ns)
		__atomic_store_n(&g_inference_ring_buf->rx_leave, 1, __ATOMIC_SEQ_CST);
}

/* A switch in the environment is on unless it is unset, empty or 0 */
static bool env_on(const char *name)
{
	const char *value = getenv(name);

	return value != NULL && value[0] != '\0' && strcmp(value, "0") != 0;
}

static uint64_t monotonic_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool queue_waiting(const struct index_queue *q)
{
	return __atomic_load_n(&q->tail, __ATOMIC_ACQUIRE) != __atomic_load_n(&q->head, __ATOMIC_ACQUIRE);
}

static bool responses_waiting(void)
{
	return queue_waiting(&g_inference_ring_buf->response_queue) ||
	       queue_waiting(&g_inference_ring_buf->reject_queue);
}

/* Nothing to receive or send for at least the next 100 us */
static bool network_idle(void)
{
	uint64_t now_ns = monotonic_ns();

	return now_ns + 100000 < __atomic_load_n(&network_due_ns, __ATOMIC_ACQUIRE) &&
	       now_ns >= __atomic_load_n(&network_look_until_ns, __ATOMIC_RELAXED) &&
	       !responses_waiting();
}

static bool service_network_slices(void)
{
	for (int tx = 0; tx < 2; ++tx) {
		cudaStream_t stream = tx ? tx_http_server : rx_tcp_stream;
		cudaError_t status = cudaStreamQuery(stream);
		if (status == cudaErrorNotReady)
			continue;
		if (status != cudaSuccess) {
			DOCA_LOG_ERR("[SLICED] %s query failed: %s", tx ? "TX" : "RX",
				     cudaGetErrorString(status));
			return false;
		}
		if (DOCA_GPUNETIO_VOLATILE(force_quit))
			return true;
		/*
		 * While the model runs, TX starts only for something to send. The last
		 * slice has ended by here, so whatever it left is still in a queue:
		 * seen now, or in the next round if it comes later.
		 */
		if (!tx) /* before the look at the times: a batch that starts from here on sets it again */
			__atomic_store_n(&g_inference_ring_buf->rx_leave, 0, __ATOMIC_SEQ_CST);
		uint64_t now_ns = monotonic_ns();
		if (tx ? __atomic_load_n(&g_inference_ring_buf->batch_running, __ATOMIC_ACQUIRE) &&
			 !responses_waiting()
		       : now_ns < __atomic_load_n(&network_due_ns, __ATOMIC_SEQ_CST) &&
			 now_ns >= __atomic_load_n(&network_look_until_ns, __ATOMIC_RELAXED)) {
			if (!tx)
				gazsi_stage_rx_paused(g_stage_trace);
			continue;
		}
		/* An ordinary slice never sets the shared stop flag. Never clear a
		 * device error to relaunch the next slice. */
		if (DOCA_GPUNETIO_VOLATILE(*cpu_exit_condition)) {
			DOCA_LOG_ERR("[SLICED] GPU requested shutdown");
			return false;
		}
		if (!tx)
			gazsi_stage_rx_slice(g_stage_trace);
		gazsi_stage_slice_begin(g_stage_trace, tx, stream);
		doca_error_t result = tx
			? kernel_http_server(stream, gpu_exit_condition, &tcp_queues, &http_queues)
			: kernel_receive_tcp(stream, gpu_exit_condition, &tcp_queues, true);
		if (result != DOCA_SUCCESS) {
			DOCA_LOG_ERR("[SLICED] %s launch failed: %s", tx ? "TX" : "RX",
				     doca_error_get_descr(result));
			return false;
		}
		gazsi_stage_slice_end(g_stage_trace, tx, stream);
	}
	return true;
}

static int resume_dataplane_after_batch(void)
{
	doca_error_t result;
	cudaError_t cuda_result;

	if (!dataplane_quiesce_enabled)
		return 0;

	pthread_mutex_lock(&dataplane_restart_lock);
	cuda_result = cudaStreamSynchronize(rx_tcp_stream);
	if (cuda_result == cudaSuccess && app_cfg.http_server)
		cuda_result = cudaStreamSynchronize(tx_http_server);
	if (cuda_result != cudaSuccess) {
		DOCA_LOG_ERR("Failed to quiesce GPUNetIO streams: %s",
			     cudaGetErrorString(cuda_result));
		DOCA_GPUNETIO_VOLATILE(force_quit) = true;
		pthread_mutex_unlock(&dataplane_restart_lock);
		return -1;
	}
	gazsi_stage_cpu(g_stage_trace, GAZSI_CPU_NET_SYNC);

	/*
	 * One RX burst can publish more requests than a fixed policy consumes in
	 * one inference.  Inspect the backlog only after both producer kernels have
	 * actually exited; otherwise the count can race an in-flight queue push
	 * and the next inference can be launched while RX still occupies the GPU.
	 */
	if (g_inference_ring_buf != NULL && pending_requests(g_inference_ring_buf) > 0) {
		uint32_t request_head = __atomic_load_n(
			&g_inference_ring_buf->request_queue.head, __ATOMIC_ACQUIRE);
		uint32_t request_tail = __atomic_load_n(
			&g_inference_ring_buf->request_queue.tail, __ATOMIC_ACQUIRE);

		/*
		 * A reserved queue position cannot still be in flight after both producer
		 * streams have synchronized.  If the queue is empty, reconcile the count
		 * against slot ownership.  This is a recovery path only; the normal backlog
		 * path returns below without scanning the control plane.
		 */
		if ((int32_t)(request_tail - request_head) <= 0) {
			uint32_t ready_count = 0;
			for (uint32_t i = 0; i < INFERENCE_RING_SIZE; i++) {
				if (__atomic_load_n(&g_inference_ring_buf->slots[i].ready,
				                    __ATOMIC_ACQUIRE) != UVM_STATUS_PARAM_READY)
					continue;
				cpu_iq_push(&g_inference_ring_buf->request_queue, (int)i);
				ready_count++;
			}

			uint32_t stale_count = pending_requests(g_inference_ring_buf);
			__atomic_store_n(&claimed_count,
			                 claimed_count + stale_count - ready_count, __ATOMIC_RELAXED);
			if (stale_count != ready_count)
				DOCA_LOG_WARN("[DATAPLANE] reconciled stale pending_count %u -> %u",
				              stale_count, ready_count);
		}

		if (pending_requests(g_inference_ring_buf) > 0) {
			pthread_mutex_unlock(&dataplane_restart_lock);
			return 0;
		}
	}

	if (DOCA_GPUNETIO_VOLATILE(force_quit)) {
		pthread_mutex_unlock(&dataplane_restart_lock);
		return -1;
	}

	DOCA_GPUNETIO_VOLATILE(*cpu_exit_condition) = 0;
	gazsi_stage_cpu(g_stage_trace, GAZSI_CPU_RESUME_CALL);
	gazsi_stage_net_resume(g_stage_trace, rx_tcp_stream);
	result = kernel_receive_tcp(rx_tcp_stream, gpu_exit_condition,
				    &tcp_queues, app_cfg.http_server);
	if (result == DOCA_SUCCESS && app_cfg.http_server)
		result = kernel_http_server(tx_http_server, gpu_exit_condition,
					    &tcp_queues, &http_queues);
	gazsi_stage_cpu(g_stage_trace, GAZSI_CPU_RESUME_RETURN);
	gazsi_stage_net_launched(g_stage_trace, rx_tcp_stream, tx_http_server);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to resume GPUNetIO after inference: %s",
			     doca_error_get_descr(result));
		DOCA_GPUNETIO_VOLATILE(force_quit) = true;
		pthread_mutex_unlock(&dataplane_restart_lock);
		return -1;
	}

	DOCA_LOG_INFO("[DATAPLANE] RX/TX resumed after inference batch");
	pthread_mutex_unlock(&dataplane_restart_lock);
	return 0;
}

/*
 * Get CPU timestamp in nanoseconds - for comparison with GPU clock64()
 */
static inline uint64_t get_timestamp_ns(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void log_slot_pressure_snapshot(const char *tag)
{
	if (!g_slot_trace || g_inference_ring_buf == NULL)
		return;

	uint32_t states[5] = {0};
	uint32_t unknown = 0;
	for (uint32_t i = 0; i < INFERENCE_RING_SIZE; i++) {
		uint32_t state = __atomic_load_n(
			&g_inference_ring_buf->slots[i].ready, __ATOMIC_ACQUIRE);
		if (state <= UVM_STATUS_CONSUMED)
			states[state]++;
		else
			unknown++;
	}

	DOCA_LOG_INFO(
		"[SLOT_PRESSURE] tag=%s occupied=%u free=%u param_ready=%u processing=%u "
		"result_ready=%u consumed=%u unknown=%u pending=%u "
		"attempts=%lu rejected=%lu completed=%lu occupied_counter=%u peak=%u",
		tag, INFERENCE_RING_SIZE - states[UVM_STATUS_FREE],
		states[UVM_STATUS_FREE], states[UVM_STATUS_PARAM_READY],
		states[UVM_STATUS_PROCESSING], states[UVM_STATUS_RESULT_READY],
		states[UVM_STATUS_CONSUMED], unknown,
		pending_requests(g_inference_ring_buf),
		(unsigned long)__atomic_load_n(
			&g_inference_ring_buf->admission_attempts, __ATOMIC_ACQUIRE),
		(unsigned long)__atomic_load_n(
			&g_inference_ring_buf->admission_rejections, __ATOMIC_ACQUIRE),
		(unsigned long)__atomic_load_n(
			&g_inference_ring_buf->completed_slots, __ATOMIC_ACQUIRE),
		__atomic_load_n(&g_inference_ring_buf->occupied_slots, __ATOMIC_ACQUIRE),
		__atomic_load_n(&g_inference_ring_buf->peak_occupied_slots, __ATOMIC_ACQUIRE));
}

/*
 * ============================================================================
 * Dynamic Batching Inference Reader
 * ============================================================================
 *
 * Collect multiple PARAM_READY slots and process in one batch inference.
 *
 */
static uint64_t batch_time_ns[BATCH_MAX_SIZE + 1]; /* when a batch of each size may end; reader only */
static int g_fixed_batch = 0;          /* 0=EWMA adaptive (default), >0=fixed batch */
static int g_fixed_max_wait_us = -1;   /* <0 keeps the original 1000 x 100us wait */
static bool g_packet_only = false;     /* GAZSI_PACKET_ONLY: no model, the GPU answers with a fixed status */
static bool g_wait_conn = false;       /* GAZSI_WAIT_RULE=conn: wait_policy.h, else wait_best.h */
static bool g_spin_wait = false;       /* GAZSI_SPIN_WAIT: never sleep while waiting */
static int g_batch_trace = 0;          /* per-batch trace; disabled for headline runs */

#define EWMA_ALPHA             0.1
#define ADAPTIVE_COLD_ROUNDS   3

/*
 * Batch collection.
 *
 * Reads control metadata only — ownership state and the record directory. It
 * produces gazsi_batch_item descriptors (slot index, record index, request
 * offset and length) that the GPU kernels use to find the payload. No request
 * byte is dereferenced here, which is why there is no text pointer in sight.
 */

/* A slot no batch can take: TX answers with a 400 and frees it */
static void refuse_slot(struct inference_ring_buffer *ring, uint32_t idx)
{
	ring->slots[idx].http_page_type = HTTP_REJECTED;
	ring->slots[idx].len = 400;
	publish_inference_result(ring, idx);
}

/*
 * Append every record of an already-claimed slot to the batch.
 *
 * Slot must be in PROCESSING, already counted as claimed, and fit.
 *
 * A slot joins a batch with all of its records or none: splitting one across
 * two batches would publish RESULT_READY while some records had never been
 * inferred, and TX would transmit unformatted bytes for them.
 *
 * Returns records appended, 0 if the slot was refused as malformed.
 */
static int append_slot_records(struct inference_ring_buffer *ring, uint32_t idx,
                               struct gazsi_batch_item *items) {
	struct inference_ring_slot *slot = &ring->slots[idx];
	uint32_t data_len = slot->len;
	uint32_t nrec = slot->record_count;

	if (nrec == 0) nrec = 1;

	if (data_len > MAX_DATA_LEN || nrec > MAX_RECORDS_PER_SLOT) {
		DOCA_LOG_WARN("Slot %u malformed (len=%u nrec=%u), refusing", idx, data_len, nrec);
		refuse_slot(ring, idx);
		return 0;
	}

	slot->t3_cpu_read = get_timestamp_ns();

	for (uint32_t r = 0; r < nrec; r++) {
		uint32_t off = slot->directory[r].offset;
		uint32_t rlen = slot->directory[r].length;

		/* Single unpacked record: the directory may carry only the total */
		if (rlen == 0 && r == 0) {
			rlen = data_len;
			off = 0;
		}

		/*
		 * Reject, do not clamp. Clamping a bad extent invents a request
		 * boundary and would hand the GPU a descriptor that addresses
		 * bytes the parser never wrote. Comparisons are overflow-safe:
		 * off is bounded first, then rlen against the remaining space, so
		 * off + rlen is never formed.
		 */
		if (off >= GAZSI_REQUEST_BYTES ||
		    rlen > (uint32_t)GAZSI_REQUEST_BYTES - off) {
			DOCA_LOG_WARN("Slot %u record %u malformed (off=%u len=%u), refusing",
				      idx, r, off, rlen);
			refuse_slot(ring, idx);
			return 0;
		}

		items[r].slot_index = idx;
		items[r].record_index = r;
		items[r].req_offset = off;
		items[r].req_length = rlen;
	}

	return (int)nrec;
}

/*
 * Take what is ready, without ever blocking on a slot that is still being published.
 * GAZSI_WAIT_NO_ROOM: the next slot holds more records than fit. It stays in the queue.
 * To take it and put it back would be wrong: RX adds to the same tail from the GPU, and
 * the two do not see each other's additions (see claimed_count).
 */
static int collect_while_waiting(struct inference_ring_buffer *ring,
                                 struct gazsi_batch_item *items, int room) {
	int count = 0;

	while (count < room) {
		int idx = gazsi_wait_claim(ring, room - count);
		if (idx < 0)
			return count > 0 || idx != GAZSI_WAIT_NO_ROOM ? count : idx;

		__atomic_fetch_add(&claimed_count, 1, __ATOMIC_RELAXED);
		count += append_slot_records(ring, (uint32_t)idx, &items[count]);
	}
	return count;
}

static int collect_ready_slots(struct inference_ring_buffer *ring,
                               struct gazsi_batch_item *items, int max_batch) {
	int n = collect_while_waiting(ring, items, max_batch);

	return n > 0 ? n : 0;
}

/*
 * Batch overlap. When a full batch is waiting before the model of the current one
 * ends, it is claimed and queued behind it: its tokenizer and the responses of the
 * current batch then run next to a model instead of between two. It starts only when
 * a full batch is pending, so nobody waits for this and the wait rule has nothing left
 * to decide. If the model ends while they are being claimed, the rest still gets
 * CLAIM_LATE_NS: one that is left behind has to wait for a whole batch.
 * The reader thread claims and publishes every slot, as without overlap.
 */
#define CLAIM_LATE_NS 100000
static bool g_overlap = false;

/*
 * The network has to be back before the model ends, also when this run is a short one.
 * So a shorter run counts at once and a longer one by 1/8.
 */
static void batch_time_note(int n, uint64_t ns)
{
	uint64_t old = batch_time_ns[n];

	batch_time_ns[n] = old == 0 || ns < old ? ns : old + (ns - old) / 8;
}

/*
 * How long the network stays off the GPU while n requests run, 0 = it does not leave.
 * After it is back, its first slices still have to get in between the kernels of the
 * model. Those kernels, and the spread of the batch time, are longer for a larger model,
 * so the network is back 1/32 of the batch time early, and network_lead_ns at least.
 */
static uint64_t network_off_for(int n)
{
	uint64_t run_ns = batch_time_ns[n], lead_ns = run_ns / 32;

	if (lead_ns < network_lead_ns)
		lead_ns = network_lead_ns;
	return run_ns > lead_ns ? run_ns - lead_ns : 0;
}

struct batch_pair {
	struct gazsi_batch_item *h_items[2], *d_items[2];
	int set;              /* the current batch */
	int next_size;        /* records queued behind it in the other set, 0 = none */
	uint64_t next_ns;     /* when their model run began */
};

static int infer_overlapped(struct batch_pair *p, struct inference_payload_plane *plane,
                            int batch_size, int submitted, long *elapsed_us)
{
	int other = 1 - p->set, done, rc = GAZSI_INFER_OK;

	p->next_size = 0;
	if (!submitted)
		rc = batch_submit_device_resident(tensorrt_model, plane, p->d_items[p->set],
		                                  batch_size, p->set, 0, NULL);
	if (rc != GAZSI_INFER_OK)
		return rc;
	while ((done = batch_model_done(p->set)) == 0) {
		if (p->next_size == 0 && inference_reader_running && !DOCA_GPUNETIO_VOLATILE(force_quit) &&
		    pending_requests(g_inference_ring_buf) >= BATCH_MAX_SIZE) {
			/* RX counts a request just before it queues it: the last one may be a moment late */
			uint64_t until_ns = monotonic_ns() + CLAIM_LATE_NS;
			int n = 0;
			while (n < BATCH_MAX_SIZE && pending_requests(g_inference_ring_buf) > 0 &&
			       (batch_model_done(p->set) == 0 || monotonic_ns() < until_ns))
				n += collect_ready_slots(g_inference_ring_buf, &p->h_items[other][n],
				                         BATCH_MAX_SIZE - n);
			if (n == 0)
				continue;
			rc = batch_submit_device_resident(tensorrt_model, plane, p->d_items[other],
			                                  n, other, 1, NULL);
			if (rc != GAZSI_INFER_OK)
				return GAZSI_INFER_ERR_FATAL;
			p->next_size = n;
		}
		batch_model_pause(p->set);
	}
	if (done < 0)
		return GAZSI_INFER_ERR_FATAL;
	if (p->next_size > 0) {
		p->next_ns = monotonic_ns();
		network_leave(p->next_ns + network_off_for(p->next_size), 0, p->next_ns);
	}
	return batch_finish_device_resident(tensorrt_model, g_inference_ring_buf, plane,
	                                    p->d_items[p->set], batch_size, p->set,
	                                    p->next_size > 0, elapsed_us, NULL);
}

/* GAZSI_PACKET_ONLY: the response body is written by the GPU here too. */
static int answer_without_model(struct inference_payload_plane *plane, const struct gazsi_batch_item *h_items,
                                const struct gazsi_batch_item *d_items, int batch_size, cudaStream_t stream) {
	if (gazsi_launch_static_response(g_inference_ring_buf, plane, d_items, batch_size, stream) != 0 ||
	    cudaStreamSynchronize(stream) != cudaSuccess)
		return -1;
	for (int i = 0; i < batch_size; i++)
		if (i + 1 == batch_size || h_items[i + 1].slot_index != h_items[i].slot_index)
			publish_inference_result(g_inference_ring_buf, h_items[i].slot_index);
	return 0;
}

/* During collection the main loop can submit both RX and TX slices.
 * The in-batch arrival rate still tunes the cost fit, but no longer gates
 * a wait: it can be zero even when peers are about to return. */
void* simple_inference_reader(void* arg) {
	struct reader_thread_args *args = (struct reader_thread_args*)arg;
	int thread_id = args->thread_id;
	(void)args->context_id;

	DOCA_LOG_INFO("[ADAPTIVE] Inference reader thread %d started (max_batch=%d)",
	              thread_id, BATCH_MAX_SIZE);

	prctl(PR_SET_TIMERSLACK, 1UL); /* short sleeps, see the main loop */
	cudaSetDevice(g_cuda_id);
	DOCA_LOG_INFO("[ADAPTIVE] Thread %d: Using GPU %d for TensorRT", thread_id, g_cuda_id);

	/*
	 * Batch descriptors, host-mapped so the GPU kernels can read them without
	 * an explicit copy. These are pure metadata (slot/record index, offset,
	 * length) — 16 bytes per record, no payload.
	 *
	 * There are deliberately no embedding, token-count or result buffers on
	 * the host: those all live in device memory now.
	 */
	struct gazsi_batch_item *h_items = NULL;
	struct gazsi_batch_item *d_items = NULL;
	if (cudaHostAlloc((void **)&h_items, 2 * BATCH_MAX_SIZE * sizeof(*h_items),
	                  cudaHostAllocMapped) != cudaSuccess ||
	    cudaHostGetDevicePointer((void **)&d_items, h_items, 0) != cudaSuccess) {
		DOCA_LOG_ERR("[ADAPTIVE] Thread %d: failed to allocate batch descriptors", thread_id);
		return NULL;
	}
	struct batch_pair pair = {{h_items, h_items + BATCH_MAX_SIZE}, {d_items, d_items + BATCH_MAX_SIZE}, 0, 0, 0};

	struct inference_payload_plane *plane = get_payload_plane_device();
	if (plane == NULL) {
		DOCA_LOG_ERR("[ADAPTIVE] Thread %d: device payload plane unavailable", thread_id);
		cudaFreeHost(h_items);
		return NULL;
	}

	/* Its own stream: work on the default one would wait for the network slices */
	cudaStream_t packet_stream = NULL;
	if (g_packet_only && cudaStreamCreateWithFlags(&packet_stream, cudaStreamNonBlocking) != cudaSuccess) {
		DOCA_LOG_ERR("[PACKET_ONLY] Thread %d: cannot create a stream", thread_id);
		cudaFreeHost(h_items);
		return NULL;
	}

	/* Adaptive batching state — all derived online, zero manual config */
	double lambda_now = 0.0;
	double c0_est = 0.0;
	double cm_est = 0.0;
	int cal_count = 0;

	/* EWMA regression: tracks E[n], E[t], E[n²], E[n×t] */
	double ew_n = 0.0, ew_t = 0.0, ew_n2 = 0.0, ew_nt = 0.0;

	double lambda_ema = 0.0, lambda_var_ema = 0.0;
	int probe_count = 0;

	uint64_t idle_since_ns = 0;
	long stat_batches = 0, stat_requests = 0, stat_waits = 0;
	long wait_hits = 0, wait_expired = 0;
	struct gazsi_wait_history history = {0};
	long stat_looks = 0, stat_overlaps = 0, stat_full = 0;
	struct gazsi_next_arrival next_arrival = {0};
	struct gazsi_batch_times batch_times = {0};

	while (inference_reader_running && !force_quit) {
		if (g_inference_ring_buf == NULL) {
			usleep(100);
			continue;
		}

		/*
		 * A fixed policy is both a wait target and a hard upper bound.  Collecting
		 * BATCH_MAX_SIZE here made fixed-1 and fixed-4 silently dispatch larger
		 * batches whenever a backlog was already present before this thread woke.
		 */
		int initial_limit = BATCH_MAX_SIZE;
		if (g_fixed_batch > 0 && g_fixed_batch < initial_limit)
			initial_limit = g_fixed_batch;
		uint64_t claim_ns = g_stage_trace ? get_timestamp_ns() : 0;
		int submitted = pair.next_size;
		if (submitted) { /* it already runs */
			pair.set = 1 - pair.set;
			h_items = pair.h_items[pair.set];
			d_items = pair.d_items[pair.set];
			stat_overlaps++;
		}
		int batch_size = submitted ? submitted
			: collect_ready_slots(g_inference_ring_buf, h_items, initial_limit);

		if (batch_size == 0) {
			for (int spin = 0; spin < 2000; spin++) {
				if (pending_requests(g_inference_ring_buf) > 0)
					break;
				__asm__ __volatile__("pause" ::: "memory");
			}
			/* No load: after 1 ms without a request, sleep between the looks */
			if (idle_since_ns == 0)
				idle_since_ns = monotonic_ns();
			else if (!g_spin_wait && monotonic_ns() - idle_since_ns > 1000000)
				rte_delay_us_sleep(10);
			continue;
		}
		idle_since_ns = 0;

		uint64_t batch_wait_start_ns = g_batch_trace ? get_timestamp_ns() : 0;
		int first_size = batch_size; /* what was ready, before any wait */
		long waits_before = stat_waits, expired_before = wait_expired;
		struct gazsi_peers peers = {0};
		uint64_t waited_ns = 0, look_until_ns = 0;

		if (g_wait_conn)
			for (int i = 0; i < batch_size; i++)
				gazsi_add_peer(&peers, &g_inference_ring_buf->slots[h_items[i].slot_index]);

		if (submitted) {
			gazsi_next_begin(&next_arrival, batch_size, claimed_count, monotonic_ns());
		} else if (g_fixed_batch > 0) {
			/* Fixed batch mode: wait until we have exactly g_fixed_batch requests */
			int target = (g_fixed_batch > BATCH_MAX_SIZE) ? BATCH_MAX_SIZE : g_fixed_batch;
			int wait_rounds = 0;
			if (g_fixed_max_wait_us < 0) {
				/* Preserve the original fixed-target sensitivity unchanged. */
				while (batch_size < target && wait_rounds < 1000) {
					usleep(100);
					int more = collect_ready_slots(g_inference_ring_buf,
					                               &h_items[batch_size],
					                               target - batch_size);
					if (more > 0) batch_size += more;
					wait_rounds++;
				}
			} else {
				/*
				 * Matched-wait control.  Use a monotonic deadline so the configured
				 * value is a total batch wait bound, not a per-poll bound.
				 */
				uint64_t deadline_ns = get_timestamp_ns()
				                     + (uint64_t)g_fixed_max_wait_us * 1000ULL;
				while (batch_size < target && get_timestamp_ns() < deadline_ns) {
					batch_size += collect_ready_slots(g_inference_ring_buf,
					                                  &h_items[batch_size],
					                                  target - batch_size);
					__asm__ __volatile__("pause" ::: "memory");
					wait_rounds++;
				}
			}
			if (wait_rounds > 0) {
				stat_waits++;
				wait_expired += batch_size < target;
			}
		} else if (g_wait_conn && !dataplane_quiesce_enabled && tensorrt_model != NULL) {
			uint64_t start_ns = monotonic_ns();
			uint64_t budget_ns = gazsi_wait_budget_ns(&history, &peers, batch_size,
			                                          start_ns, c0_est);
			if (budget_ns) {
				int initial_size = batch_size;
				stat_waits++;
				while (inference_reader_running && !DOCA_GPUNETIO_VOLATILE(force_quit)) {
					if (monotonic_ns() - start_ns >= budget_ns) {
						wait_expired++;
						break;
					}
					int room = BATCH_MAX_SIZE - batch_size;
					int idx = gazsi_wait_claim(g_inference_ring_buf, room);
					if (idx == GAZSI_WAIT_NO_ROOM)
						break;
					if (idx < 0) {
						__asm__ __volatile__("pause" ::: "memory");
						continue;
					}
					__atomic_fetch_add(&claimed_count, 1, __ATOMIC_RELAXED);
					int added = append_slot_records(g_inference_ring_buf, (uint32_t)idx,
					                                &h_items[batch_size]);
					if (added == 0)
						break;
					gazsi_add_peer(&peers, &g_inference_ring_buf->slots[idx]);
					batch_size += added;
					if (batch_size == BATCH_MAX_SIZE ||
					    gazsi_missing_peers(&history.last, &peers) == 0)
						break;
				}
				waited_ns = monotonic_ns() - start_ns;
				if (batch_size > initial_size)
					wait_hits++;
			}
		} else if (!dataplane_quiesce_enabled && tensorrt_model != NULL) {
			uint64_t start_ns = monotonic_ns(), until_ns;
			int more = 1;

			gazsi_next_begin(&next_arrival, batch_size, claimed_count, start_ns);
			while (more > 0 && (until_ns = gazsi_best_until_ns(&next_arrival, &batch_times)) != 0) {
				stat_waits++;
				while ((more = collect_while_waiting(g_inference_ring_buf, &h_items[batch_size],
				                                     BATCH_MAX_SIZE - batch_size)) == 0 &&
				       monotonic_ns() < until_ns &&
				       inference_reader_running && !DOCA_GPUNETIO_VOLATILE(force_quit))
					__asm__ __volatile__("pause" ::: "memory");
				uint64_t now_ns = monotonic_ns();
				if (more > 0) {
					wait_hits++;
					batch_size += more;
					gazsi_next_came(&next_arrival, &batch_times, batch_size, claimed_count, now_ns);
				}
				wait_expired += more == 0;
				waited_ns = now_ns - start_ns;
			}
			look_until_ns = gazsi_best_look_ns(&next_arrival, &batch_times);
			stat_looks += look_until_ns != 0;
		}

		if (g_packet_only) {
			if (answer_without_model(plane, h_items, d_items, batch_size, packet_stream) != 0) {
				DOCA_LOG_ERR("[PACKET_ONLY] FATAL: cannot write responses, stopping the server");
				DOCA_GPUNETIO_VOLATILE(force_quit) = true;
				break;
			}
			stat_batches++;
			stat_requests += batch_size;
			if (resume_dataplane_after_batch() != 0)
				break;
			continue;
		}

		gazsi_stage_begin(g_stage_trace, claim_ns, g_inference_ring_buf, h_items, batch_size);

		if (g_batch_trace) {
			uint64_t batch_wait_us = (get_timestamp_ns() - batch_wait_start_ns) / 1000ULL;
			if (!g_fixed_batch)
				batch_wait_us = waited_ns / 1000ULL;
			uint32_t pending_now = pending_requests(g_inference_ring_buf);
			DOCA_LOG_INFO("[BATCH_TRACE] policy=%s target=%d first=%d batch=%d waits=%ld expired=%ld wait_us=%lu pending=%u early=%d",
			              g_fixed_batch > 0 ? "fixed" : "adaptive",
			              g_fixed_batch > 0 ? g_fixed_batch : BATCH_MAX_SIZE,
			              first_size, batch_size, stat_waits - waits_before, wait_expired - expired_before,
			              (unsigned long)batch_wait_us, pending_now, submitted > 0);
		}

		if ((stat_batches & 0x1FF) == 0)
			DOCA_LOG_INFO("[ADAPTIVE] batch=%d λ=%.0f/s c₀=%.0f c_m=%.0f α=%.2f probe_cv=%.2f",
			              batch_size, lambda_now * 1e6, c0_est, cm_est,
			              (probe_count > 2 && lambda_ema > 1e-9)
			              ? 0.05 + 0.45 * fmin(sqrt(lambda_var_ema) / lambda_ema, 1.0)
			              : EWMA_ALPHA,
			              (lambda_ema > 1e-9) ? sqrt(lambda_var_ema) / lambda_ema : 0.0);

		uint32_t pending_before = pending_requests(g_inference_ring_buf);

		if (tensorrt_model != NULL) {
			uint64_t t4 = get_timestamp_ns();
			for (int i = 0; i < batch_size; i++)
				g_inference_ring_buf->slots[h_items[i].slot_index].t4_tensorrt_start = t4;

			/*
			 * Tokenize, infer and format entirely on the GPU. Returns after
			 * the format kernel has completed, which is the ordering point we
			 * need before publishing RESULT_READY.
			 */
			long elapsed_us = 0;
			uint64_t batch_start_ns = submitted ? pair.next_ns : monotonic_ns();
			uint64_t network_off_ns = network_off_for(batch_size);
			if (!submitted) {
				network_leave(batch_start_ns + network_off_ns, look_until_ns, batch_start_ns);
				__atomic_store_n(&g_inference_ring_buf->batch_running,
						 network_lead_ns != UINT64_MAX, __ATOMIC_RELEASE);
			}
			int infer_rc = g_overlap
				? infer_overlapped(&pair, plane, batch_size, submitted, &elapsed_us)
				: batch_infer_device_resident(tensorrt_model,
			                                      g_inference_ring_buf,
			                                      plane, d_items,
			                                      batch_size, &elapsed_us,
			                                      g_stage_trace);
			if (pair.next_size == 0) {
				__atomic_store_n(&network_due_ns, 0, __ATOMIC_RELEASE);
				__atomic_store_n(&g_inference_ring_buf->batch_running, 0, __ATOMIC_RELEASE);
			}
			batch_time_note(batch_size, (pair.next_size ? pair.next_ns : monotonic_ns()) - batch_start_ns);

			uint64_t t5 = get_timestamp_ns();
			for (int i = 0; i < batch_size; i++)
				g_inference_ring_buf->slots[h_items[i].slot_index].t5_tensorrt_end = t5;

			if (infer_rc != GAZSI_INFER_OK) {
				/*
				 * Two very different failures share this branch.
				 *
				 * A batch-level failure is answered explicitly: the
				 * error body is written by a GPU kernel, so the CPU
				 * still never touches a payload byte, and dropping
				 * the slot instead would leave the client hanging
				 * until it times out.
				 *
				 * A fatal failure means CUDA, TensorRT, device
				 * residency, tensor binding or the CUDA graph is
				 * broken. None of those heal by themselves, so
				 * emitting an error body would just turn a dead
				 * server into one that answers every request with
				 * "inference_failed" while still looking alive. Stop
				 * serving and let the app tear down.
				 */
				int fatal = gazsi_infer_is_fatal(infer_rc);
				history = (struct gazsi_wait_history){0};

				if (fatal)
					DOCA_LOG_ERR("[ADAPTIVE] FATAL: inference pipeline unusable (rc=%d), stopping the server",
					             infer_rc);
				else
					DOCA_LOG_WARN("[ADAPTIVE] device-resident inference failed, emitting error for %d records",
					              batch_size);

				/* The slots stay as they are: the server ends, and the GPU may still use them */
				if (fatal) {
					DOCA_GPUNETIO_VOLATILE(force_quit) = true;
					break;
				}

				/* TX answers a record that has no response with a 500 */
				for (int i = 0; i < batch_size; i++)
					g_inference_ring_buf->slots[h_items[i].slot_index]
						.directory[h_items[i].record_index].resp_length = 0;
				for (int i = 0; i < batch_size; i++)
					if (i + 1 == batch_size ||
					    h_items[i + 1].slot_index != h_items[i].slot_index)
						publish_inference_result(g_inference_ring_buf, h_items[i].slot_index);
				if (resume_dataplane_after_batch() != 0)
					break;
				continue;
			}

			if (!g_wait_conn && !g_fixed_batch && !dataplane_quiesce_enabled) {
				gazsi_next_batch_done(&next_arrival, &batch_times, &arrivals,
				                      pending_requests(g_inference_ring_buf) + pair.next_size,
				                      network_off_ns == 0 ? UINT64_MAX : look_until_ns, t5);
				gazsi_batch_time_add(&batch_times, batch_size, elapsed_us);
			}

			uint32_t pending_after = pending_requests(g_inference_ring_buf) + pair.next_size;
			int n_arrived = (int)pending_after - (int)pending_before;
			if (n_arrived < 0) n_arrived = 0;

			/*
			 * Response bytes are already in the device payload plane, written
			 * by the format kernel, and batch_infer_device_resident has
			 * synchronised. Publishing is a control-plane state change only:
			 * one release-store and one queue push per slot.
			 */
			uint64_t t6 = get_timestamp_ns();
			if (!g_fixed_batch && !dataplane_quiesce_enabled)
				gazsi_note_publish(&history, &peers, t6, elapsed_us);
			gazsi_stage_cpu(g_stage_trace, GAZSI_CPU_PUBLISH);
			for (int i = 0; i < batch_size; i++) {
				uint32_t slot_idx = h_items[i].slot_index;

				/* Publish once per slot, after its last record */
				if (i + 1 < batch_size && h_items[i + 1].slot_index == slot_idx)
					continue;

				g_inference_ring_buf->slots[slot_idx].t6_cpu_wrote_uvm = t6;
				publish_inference_result(g_inference_ring_buf, slot_idx);
			}
			gazsi_stage_cpu(g_stage_trace, GAZSI_CPU_PUBLISHED);
			int resume_rc = resume_dataplane_after_batch();
			gazsi_stage_commit(g_stage_trace, dataplane_quiesce_enabled);

			/* Statistics and the log line, now that no response waits for them */
			lambda_now = (elapsed_us > 0)
				? (double)n_arrived / (double)elapsed_us
				: 0.0;

			if (probe_count == 0) {
				lambda_ema = lambda_now;
				lambda_var_ema = 0.0;
			} else {
				double diff = lambda_now - lambda_ema;
				lambda_var_ema = 0.1 * diff * diff + 0.9 * lambda_var_ema;
				lambda_ema = 0.1 * lambda_now + 0.9 * lambda_ema;
			}
			probe_count++;

			/* EWMA online regression: T(n) = c₀ + n × c_m */
			double nd = (double)batch_size;
			double td = (double)elapsed_us;

			double alpha = EWMA_ALPHA;
			if (probe_count > 2 && lambda_ema > 1e-9) {
				double cv = sqrt(lambda_var_ema) / lambda_ema;
				alpha = 0.05 + 0.45 * (cv > 1.0 ? 1.0 : cv);
			}

			if (cal_count == 0) {
				ew_n = nd; ew_t = td;
				ew_n2 = nd * nd; ew_nt = nd * td;
			} else {
				ew_n  = alpha * nd      + (1.0 - alpha) * ew_n;
				ew_t  = alpha * td      + (1.0 - alpha) * ew_t;
				ew_n2 = alpha * nd * nd + (1.0 - alpha) * ew_n2;
				ew_nt = alpha * nd * td + (1.0 - alpha) * ew_nt;
			}
			cal_count++;

			double var_n = ew_n2 - ew_n * ew_n;
			if (var_n < 1e-6) var_n = 1e-6;
			if (cal_count >= ADAPTIVE_COLD_ROUNDS && var_n > 0.01) {
				cm_est = (ew_nt - ew_n * ew_t) / var_n;
				c0_est = ew_t - cm_est * ew_n;
				if (!isfinite(cm_est) || cm_est < 5.0) cm_est = 5.0;
				if (!isfinite(c0_est) || c0_est < 50.0) c0_est = 50.0;
			}

			stat_batches++;
			stat_full += batch_size == BATCH_MAX_SIZE;
			stat_requests += batch_size;

			/* Per-stage timing accumulation for profiling */
			{
				static uint64_t sum_t3t4 = 0, sum_t4t5 = 0, sum_t5t6 = 0;
				static uint64_t prof_count = 0;
				for (int i = 0; i < batch_size; i++) {
					struct inference_ring_slot *s = &g_inference_ring_buf->slots[h_items[i].slot_index];
					uint64_t dt34 = t4 - s->t3_cpu_read;
					uint64_t dt45 = t5 - t4;
					uint64_t dt56 = t6 - t5;
					sum_t3t4 += dt34;
					sum_t4t5 += dt45;
					sum_t5t6 += dt56;
					prof_count++;
				}
				static uint64_t last_print = 0;
				static double baseline_infer_us = 0;
				if (prof_count >= 100 && prof_count - last_print >= 5000) {
					last_print = prof_count;
					double avg_infer = (double)sum_t4t5 / prof_count / 1000.0;
					if (baseline_infer_us < 1.0)
						baseline_infer_us = avg_infer;
					double drift_pct = (avg_infer - baseline_infer_us) / baseline_infer_us * 100.0;
					fprintf(stderr, "[PROFILE] n=%lu queue+tok=%.1fµs infer=%.1fµs result=%.1fµs total=%.1fµs drift=%.1f%%\n",
						(unsigned long)prof_count,
						(double)sum_t3t4 / prof_count / 1000.0,
						avg_infer,
						(double)sum_t5t6 / prof_count / 1000.0,
						(double)(sum_t3t4 + sum_t4t5 + sum_t5t6) / prof_count / 1000.0,
						drift_pct);
					if (drift_pct > 15.0) {
						fprintf(stderr, "[DRIFT] inference +%.0f%%, resetting profiler baseline\n", drift_pct);
						baseline_infer_us = avg_infer;
						sum_t3t4 = sum_t4t5 = sum_t5t6 = 0;
						prof_count = 0;
					}
				}
			}

			DOCA_LOG_INFO("[ADAPTIVE] done batch=%d %ldµs (%.1f/req) arrived=%d λ=%.0f/s%s",
			              batch_size, elapsed_us, (float)elapsed_us / batch_size,
			              n_arrived, lambda_now * 1e6, submitted ? " overlapped" : "");

			if (resume_rc != 0) /* also how a stop request ends the loop */
				break;
		}
	}

	if (stat_batches > 0) {
		DOCA_LOG_INFO("[ADAPTIVE] === Final Stats ===");
		DOCA_LOG_INFO("[ADAPTIVE] batches=%ld reqs=%ld avg_batch=%.2f waits=%ld",
		              stat_batches, stat_requests,
		              (double)stat_requests / stat_batches, stat_waits);
		if (!g_fixed_batch)
			DOCA_LOG_INFO("[ADAPTIVE] wait_hits=%ld wait_expired=%ld looks=%ld",
			              wait_hits, wait_expired, stat_looks);
		if (g_overlap)
			DOCA_LOG_INFO("[ADAPTIVE] overlapped batches=%ld (%.1f%% of all, %.1f%% of the %ld full ones)",
			              stat_overlaps, 100.0 * stat_overlaps / stat_batches,
			              stat_full ? 100.0 * stat_overlaps / stat_full : 0.0, stat_full);
		DOCA_LOG_INFO("[ADAPTIVE] c₀=%.0fµs c_m=%.0fµs λ=%.0f/s (cal=%d)",
		              c0_est, cm_est, lambda_now * 1e6, cal_count);
	}
	if (g_host_staging) {
		uint64_t reqs, d2h, h2d;
		get_host_staging_totals(&reqs, &d2h, &h2d);
		DOCA_LOG_INFO("[HOST_STAGING] requests=%lu d2h_bytes=%lu h2d_bytes=%lu bytes_per_request_each_way=%.1f",
		              (unsigned long)reqs, (unsigned long)d2h, (unsigned long)h2d,
		              reqs > 0 ? (double)d2h / reqs : 0.0);
	}

	/* A batch queued behind the last one: like the requests still waiting, it gets no answer */
	while (pair.next_size > 0 && batch_model_done(1 - pair.set) == 0)
		usleep(100);

	DOCA_LOG_INFO("[ADAPTIVE] Thread %d stopped", thread_id);
	cudaFreeHost(pair.h_items[0]);
	return NULL;
}

/*
 * DOCA PE callback to be invoked if any Eth Txq get an error
 * sending packets.
 *
 * @event_error [in]: DOCA PE event error handler
 * @event_user_data [in]: custom user data set at registration time
 */
void error_send_packet_cb(struct doca_eth_txq_gpu_event_error_send_packet *event_error, union doca_data event_user_data)
{
	uint16_t packet_index;

	doca_eth_txq_gpu_event_error_send_packet_get_position(event_error, &packet_index);
	DOCA_LOG_INFO("Error in send queue %ld, packet %d. Gracefully killing the app",
		      event_user_data.u64,
		      packet_index);
	DOCA_GPUNETIO_VOLATILE(force_quit) = true;
}

/*
 * Get timestamp in nanoseconds
 *
 * @sec [out]: seconds
 * @return: UTC timestamp
 */
static uint64_t get_ns(uint64_t *sec)
{
	struct timespec t;
	int ret;

	ret = clock_gettime(CLOCK_REALTIME, &t);
	if (ret != 0)
		exit(EXIT_FAILURE);

	(*sec) = (uint64_t)t.tv_sec;

	return (uint64_t)t.tv_nsec + (uint64_t)t.tv_sec * 1000 * 1000 * 1000;
}

/*
 * CPU thread to print statistics from GPU filtering on the console
 *
 * @args [in]: thread input args
 */
static void stats_core(void *args)
{
	(void)args;

	doca_error_t result = DOCA_SUCCESS;
	enum doca_gpu_semaphore_status status;
	struct stats_tcp tcp_st[MAX_QUEUES] = {0};
	uint32_t sem_idx_tcp[MAX_QUEUES] = {0};
	uint64_t start_time_sec = 0;
	uint64_t interval_print = 0;
	uint64_t interval_sec = 0;
	struct stats_tcp *custom_tcp_st;

	DOCA_LOG_INFO("Core %u is reporting filter stats", rte_lcore_id());
	get_ns(&start_time_sec);
	interval_print = get_ns(&interval_sec);
	while (DOCA_GPUNETIO_VOLATILE(force_quit) == false) {
		bool idle = true;

		/* Check TCP packets */
		for (int idxq = 0; idxq < tcp_queues.numq; idxq++) {
			result = doca_gpu_semaphore_get_status(tcp_queues.sem_cpu[idxq], sem_idx_tcp[idxq], &status);
			if (result != DOCA_SUCCESS) {
				DOCA_LOG_ERR("TCP semaphore error");
				DOCA_GPUNETIO_VOLATILE(force_quit) = true;
				return;
			}

			if (status == DOCA_GPU_SEMAPHORE_STATUS_READY) {
				idle = false;
				result = doca_gpu_semaphore_get_custom_info_addr(tcp_queues.sem_cpu[idxq],
										 sem_idx_tcp[idxq],
										 (void **)&(custom_tcp_st));
				if (result != DOCA_SUCCESS) {
					DOCA_LOG_ERR("TCP semaphore get address error");
					DOCA_GPUNETIO_VOLATILE(force_quit) = true;
					return;
				}

				tcp_st[idxq].http += custom_tcp_st->http;
				tcp_st[idxq].http_head += custom_tcp_st->http_head;
				tcp_st[idxq].http_get += custom_tcp_st->http_get;
				tcp_st[idxq].http_post += custom_tcp_st->http_post;
				tcp_st[idxq].tcp_syn += custom_tcp_st->tcp_syn;
				tcp_st[idxq].tcp_fin += custom_tcp_st->tcp_fin;
				tcp_st[idxq].tcp_ack += custom_tcp_st->tcp_ack;
				tcp_st[idxq].others += custom_tcp_st->others;
				tcp_st[idxq].total += custom_tcp_st->total;

				result = doca_gpu_semaphore_set_status(tcp_queues.sem_cpu[idxq],
								       sem_idx_tcp[idxq],
								       DOCA_GPU_SEMAPHORE_STATUS_FREE);
				if (result != DOCA_SUCCESS) {
					DOCA_LOG_ERR("TCP semaphore %d error", sem_idx_tcp[idxq]);
					DOCA_GPUNETIO_VOLATILE(force_quit) = true;
					return;
				}

				sem_idx_tcp[idxq] = (sem_idx_tcp[idxq] + 1) % tcp_queues.nums;
			}
		}

		if ((get_ns(&interval_sec) - interval_print) > 5000000000) {
			printf("\nSeconds %ld\n", interval_sec - start_time_sec);

			for (int idxq = 0; idxq < tcp_queues.numq; idxq++) {
				printf("[TCP] QUEUE: %d HTTP: %d GET: %d POST: %d SYN: %d FIN: %d ACK: %d OTHER: %d TOTAL: %d\n",
				       idxq,
				       tcp_st[idxq].http,
				       tcp_st[idxq].http_get,
				       tcp_st[idxq].http_post,
				       tcp_st[idxq].tcp_syn,
				       tcp_st[idxq].tcp_fin,
				       tcp_st[idxq].tcp_ack,
				       tcp_st[idxq].others,
				       tcp_st[idxq].total);
			}

			interval_print = get_ns(&interval_sec);
		}
		if (idle)
			rte_delay_us_sleep(1000);
	}
}

/*
 * Signal handler to quit application gracefully
 *
 * @signum [in]: signal received
 */
static void signal_handler(int signum)
{
	if (signum == SIGINT || signum == SIGTERM) {
		DOCA_LOG_INFO("Signal %d received, preparing to exit!", signum);
		DOCA_GPUNETIO_VOLATILE(force_quit) = true;
	}
}

/*
 * GPU packet processing application main function
 *
 * @argc [in]: command line arguments size
 * @argv [in]: array of command line arguments
 * @return: EXIT_SUCCESS on success and EXIT_FAILURE otherwise
 */
int main(int argc, char **argv)
{
	doca_error_t result;
	bool slice_failed = false;
	int current_lcore = 0;
	int cuda_id;
	cudaError_t cuda_ret;
	struct doca_log_backend *sdk_log;

	/* Register a logger backend */
	result = doca_log_backend_create_standard();
	if (result != DOCA_SUCCESS)
		return EXIT_FAILURE;

	/* Register a logger backend for internal SDK errors and warnings */
	result = doca_log_backend_create_with_file_sdk(stderr, &sdk_log);
	if (result != DOCA_SUCCESS)
		return EXIT_FAILURE;
	result = doca_log_backend_set_sdk_level(sdk_log, DOCA_LOG_LEVEL_WARNING);
	if (result != DOCA_SUCCESS)
		return EXIT_FAILURE;

	DOCA_LOG_INFO("===========================================================");
	DOCA_LOG_INFO("DOCA version: %s", doca_version());
	DOCA_LOG_INFO("===========================================================");

	/* Basic DPDK initialization */
	result = doca_argp_init("gpunet", &app_cfg);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to init ARGP resources: %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	result = register_application_params();
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to parse application input: %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	result = doca_argp_start(argc, argv);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to parse application input: %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	DOCA_LOG_INFO("Options enabled:\n\tGPU %s\n\tNIC %s\n\tGPU Rx queues %d\n\tGPU HTTP server enabled %s",
		      app_cfg.gpu_pcie_addr,
		      app_cfg.nic_pcie_addr,
		      app_cfg.queue_num,
		      (app_cfg.http_server == true ? "Yes" : "No"));

	/* In a multi-GPU system, ensure CUDA refers to the right GPU device */
	cuda_ret = cudaDeviceGetByPCIBusId(&cuda_id, app_cfg.gpu_pcie_addr);
	if (cuda_ret != cudaSuccess) {
		DOCA_LOG_ERR("Invalid GPU bus id provided %s", app_cfg.gpu_pcie_addr);
		return DOCA_ERROR_INVALID_VALUE;
	}

	const char *fb_env = getenv("GAZSI_FIXED_BATCH");
	if (fb_env) {
		g_fixed_batch = atoi(fb_env);
		if (g_fixed_batch < 0 || g_fixed_batch > BATCH_MAX_SIZE) {
			DOCA_LOG_ERR("Invalid GAZSI_FIXED_BATCH='%s' (expected 0..%d)",
			             fb_env, BATCH_MAX_SIZE);
			return DOCA_ERROR_INVALID_VALUE;
		}
		DOCA_LOG_INFO("Fixed batch mode: batch=%d", g_fixed_batch);
	}
	const char *fixed_wait_env = getenv("GAZSI_FIXED_MAX_WAIT_US");
	if (fixed_wait_env) {
		char *end = NULL;
		long fixed_wait_us = strtol(fixed_wait_env, &end, 10);
		if (end == fixed_wait_env || *end != '\0' ||
		    fixed_wait_us < 0 || fixed_wait_us > 10000000) {
			DOCA_LOG_ERR("Invalid GAZSI_FIXED_MAX_WAIT_US='%s' (expected 0..10000000)",
			             fixed_wait_env);
			return DOCA_ERROR_INVALID_VALUE;
		}
		g_fixed_max_wait_us = (int)fixed_wait_us;
		DOCA_LOG_INFO("Fixed batch maximum wait: %d us", g_fixed_max_wait_us);
	}
	if (env_on("GAZSI_BATCH_TRACE")) {
		g_batch_trace = 1;
		DOCA_LOG_INFO("Per-batch distribution trace enabled (explanatory run only)");
	}
	if (env_on("GAZSI_SLOT_TRACE")) {
#ifndef GAZSI_SLOT_STATS
		DOCA_LOG_ERR("GAZSI_SLOT_TRACE needs a build with -DGAZSI_SLOT_STATS");
		return DOCA_ERROR_INVALID_VALUE;
#endif
		g_slot_trace = 1;
		DOCA_LOG_INFO("Live TCP slot-pressure telemetry enabled (explanatory run only)");
	}
	g_spin_wait = env_on("GAZSI_SPIN_WAIT");
	if (g_spin_wait)
		enable_spin_wait();
	DOCA_LOG_INFO("Batch dispatch %s while it waits", g_spin_wait ? "spins" : "sleeps");
	const char *staging_env = getenv("GAZSI_HOST_STAGING");
	if (staging_env != NULL && staging_env[0] != '\0' && strcmp(staging_env, "0") != 0) {
		g_host_staging = 1;
		enable_host_staging();
		DOCA_LOG_INFO("Host staging ablation enabled: model input and one output vector per request make one pinned-host round trip");
	}
	/*
	 * Network kernels normally run in short slices between batches.
	 * GAZSI_QUIESCE_DATAPLANE=1 pauses persistent kernels around each batch
	 * instead; GAZSI_SLICED_IO=0 leaves persistent kernels running.
	 */
	const char *quiesce_env = getenv("GAZSI_QUIESCE_DATAPLANE");
	const char *slice_env = getenv("GAZSI_SLICED_IO");
	dataplane_quiesce_enabled = quiesce_env != NULL && quiesce_env[0] != '\0' &&
				    strcmp(quiesce_env, "0") != 0;
	bool sliced_io = app_cfg.http_server && !dataplane_quiesce_enabled &&
			 (slice_env == NULL || strcmp(slice_env, "0") != 0);
	DOCA_LOG_INFO("Network kernels: %s",
		      sliced_io ? "sliced" : dataplane_quiesce_enabled ? "paused per batch" : "persistent");
	const char *rule_env = getenv("GAZSI_WAIT_RULE");
	if (rule_env != NULL && strcmp(rule_env, "best") != 0 && strcmp(rule_env, "conn") != 0) {
		DOCA_LOG_ERR("Invalid GAZSI_WAIT_RULE='%s' (expected best or conn)", rule_env);
		return DOCA_ERROR_INVALID_VALUE;
	}
	g_wait_conn = rule_env != NULL && strcmp(rule_env, "conn") == 0;
	if (g_fixed_batch == 0) {
		DOCA_LOG_INFO("Dispatch policy: adaptive (rule %s, %s maximum wait %d us)",
		              g_wait_conn ? "conn" : "best", g_wait_conn ? "total" : "single", ADAPTIVE_MAX_WAIT_US);
	} else if (g_fixed_max_wait_us < 0) {
		DOCA_LOG_INFO("Dispatch policy: fixed-%d (original 1000 x 100 us wait)",
		              g_fixed_batch);
	} else {
		DOCA_LOG_INFO("Dispatch policy: fixed-%d (total maximum wait %d us)",
		              g_fixed_batch, g_fixed_max_wait_us);
	}
	const char *packet_env = getenv("GAZSI_PACKET_ONLY");
	g_packet_only = packet_env != NULL && packet_env[0] != '\0' && strcmp(packet_env, "0") != 0;
	const char *lead_env = getenv("GAZSI_NETWORK_LEAD_US");
	if (lead_env != NULL) {
		char *end = NULL;
		long lead_us = strtol(lead_env, &end, 10);
		if (end == lead_env || *end != '\0' || lead_us < -1 || lead_us > 1000000) {
			DOCA_LOG_ERR("Invalid GAZSI_NETWORK_LEAD_US='%s' (expected -1..1000000)", lead_env);
			return DOCA_ERROR_INVALID_VALUE;
		}
		network_lead_ns = lead_us < 0 ? UINT64_MAX : (uint64_t)lead_us * 1000ULL;
		if (sliced_io)
			DOCA_LOG_INFO("Network slices while a batch runs: %s (%ld us)",
			              lead_us < 0 ? "all the time" : "only before its end", lead_us);
	}
	int packing_enabled = env_on("GAZSI_ENABLE_PACKING");
	if (packing_enabled && g_fixed_batch > 0 && g_fixed_batch < MAX_RECORDS_PER_SLOT) {
		DOCA_LOG_ERR("GAZSI_FIXED_BATCH=%d cannot take a packed slot of up to %d requests",
		             g_fixed_batch, MAX_RECORDS_PER_SLOT);
		return EXIT_FAILURE;
	}
	if (packing_enabled)
		DOCA_LOG_INFO("Multi-record packing enabled");

	g_cuda_id = cuda_id;
	cudaFree(0);
	cudaSetDevice(cuda_id);

	result = init_doca_device(app_cfg.nic_pcie_addr, &ddev, &dpdk_dev_port_id);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Function init_doca_device returned %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	const char *stage_trace_env = getenv("GAZSI_STAGE_TRACE");
	if (stage_trace_env != NULL && stage_trace_env[0] != '\0') {
		g_stage_trace = gazsi_stage_open(stage_trace_env);
		if (g_stage_trace == NULL) {
			DOCA_LOG_ERR("Cannot create stage trace '%s' (it must not exist yet)", stage_trace_env);
			return EXIT_FAILURE;
		}
		DOCA_LOG_INFO("Per-batch stage trace enabled (explanatory run only): %s", stage_trace_env);
	}
	const char *overlap_env = getenv("GAZSI_BATCH_OVERLAP");
	g_overlap = (overlap_env == NULL || strcmp(overlap_env, "0") != 0) && sliced_io && !g_fixed_batch &&
		!g_packet_only && !g_host_staging && !packing_enabled && g_stage_trace == NULL;
	if (g_overlap)
		enable_batch_overlap();

	/* Initialize DOCA GPU instance */
	result = doca_gpu_create(app_cfg.gpu_pcie_addr, &gpu_dev);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Function doca_gpu_create returned %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	/* Run TensorRT on the same CUDA device selected for GPUNetIO. */
	cudaSetDevice(cuda_id);
	DOCA_LOG_INFO("Using CUDA device %d for GPUNetIO and TensorRT", cuda_id);
	if (init_tensorrt_gpu_buffers(cuda_id) != 0) {
		DOCA_LOG_ERR("Failed to initialize TensorRT GPU buffers");
		return EXIT_FAILURE;
	}


	const char *engine_path = app_cfg.engine_path;
	if (engine_path[0] == '\0' && !g_packet_only) {
		DOCA_LOG_ERR("No TensorRT engine given, use -e <engine>");
		return EXIT_FAILURE;
	}
	if (!g_packet_only) {
		DOCA_LOG_INFO("Loading TensorRT engine: %s", engine_path);
		tensorrt_model = load_tensorrt_engine(engine_path);
	}
	if (g_packet_only) {
		DOCA_LOG_INFO("Packet-only mode: no model is loaded, every request gets a fixed status");
	} else if (tensorrt_model) {
		DOCA_LOG_INFO("TensorRT model loaded on CUDA device %d", cuda_id);

		/* Warmup TensorRT to eliminate cold start latency */
		DOCA_LOG_INFO("[WARMUP] Warming up TensorRT contexts...");
		float temp_embeddings[32768];
		int temp_token_count;
		#define WARMUP_ITERATIONS 10

		const char *warmup_long_text =
			"The quick brown fox jumps over the lazy dog. "
			"This is a comprehensive warmup text designed to exercise "
			"the full tokenization and inference pipeline. "
			"Machine learning models require proper initialization "
			"to achieve optimal performance. GPU memory access patterns "
			"and CUDA kernel execution paths should be exercised "
			"before serving real user requests. This ensures consistent "
			"low latency for all subsequent inference operations.";

		const char *warmup_short_text = "hello world test";

		for (int i = 0; i < NUM_INFERENCE_THREADS; i++) {
			DOCA_LOG_INFO("[WARMUP] Warming up context %d...", i);

			for (int j = 0; j < 5; j++) {
				simple_tokenize_and_infer_with_context(tensorrt_model, i,
					warmup_long_text, temp_embeddings, &temp_token_count);
			}

			for (int j = 0; j < 5; j++) {
				simple_tokenize_and_infer_with_context(tensorrt_model, i,
					warmup_short_text, temp_embeddings, &temp_token_count);
			}

			DOCA_LOG_INFO("[WARMUP] Context %d done (%d iterations)", i, WARMUP_ITERATIONS);
		}
		DOCA_LOG_INFO("[WARMUP] All %d contexts warmed up (%d total inferences)", NUM_INFERENCE_THREADS, NUM_INFERENCE_THREADS * WARMUP_ITERATIONS);

		if (init_cuda_graphs_device_resident(tensorrt_model) == 0) {
			DOCA_LOG_INFO("Device-resident CUDA Graphs initialized for batch sizes 1-8");
		} else {
			DOCA_LOG_WARN("CUDA Graph init failed, using enqueueV3 path: every batch is slower");
		}
		g_overlap = g_overlap && batch_overlap_ready();
		DOCA_LOG_INFO("Batch overlap %s", g_overlap ? "on" : "off");
	} else {
		DOCA_LOG_ERR("Cannot load TensorRT engine: %s", engine_path);
		return EXIT_FAILURE;
	}

	/* Keep the selected single-GPU context active for GPUNetIO. */
	cudaSetDevice(cuda_id);
	DOCA_LOG_INFO("Keeping CUDA device %d active for DOCA initialization", cuda_id);


	df_port = init_doca_flow(dpdk_dev_port_id, app_cfg.queue_num);
	if (df_port == NULL) {
		DOCA_LOG_ERR("FAILED: init_doca_flow");
		return EXIT_FAILURE;
	}

	result = doca_pe_create(&pe);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Unable to create pe queue: %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	result = create_tcp_queues(&tcp_queues,
				   df_port,
				   gpu_dev,
				   ddev,
				   app_cfg.queue_num,
				   STATS_ITEMS,
				   app_cfg.http_server,
				   &http_queues,
				   pe,
				   &error_send_packet_cb);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Function create_tcp_queues returned %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	/* Create root control pipe to route tcp packets */
	result = create_root_pipe(&tcp_queues, df_port);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Function create_root_pipe returned %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	/* Gracefully terminate app if ctrlc */
	DOCA_GPUNETIO_VOLATILE(force_quit) = false;
	signal(SIGINT, signal_handler);
	signal(SIGTERM, signal_handler);

	cudaError_t res_rt = cudaSuccess;
	int least_stream_priority = 0;
	int greatest_stream_priority = 0;

	res_rt = cudaDeviceGetStreamPriorityRange(&least_stream_priority,
						   &greatest_stream_priority);
	if (res_rt != cudaSuccess) {
		DOCA_LOG_ERR("Function cudaDeviceGetStreamPriorityRange error %d", res_rt);
		return EXIT_FAILURE;
	}
	DOCA_LOG_INFO("CUDA stream priority range %d..%d; using %d for GPUNetIO",
		      greatest_stream_priority, least_stream_priority, least_stream_priority);

	res_rt = cudaStreamCreateWithPriority(&rx_tcp_stream,
					   cudaStreamNonBlocking,
					   least_stream_priority);
	if (res_rt != cudaSuccess) {
		DOCA_LOG_ERR("Function cudaStreamCreateWithPriority error %d", res_rt);
		return EXIT_FAILURE;
	}

	if (app_cfg.http_server) {
		res_rt = cudaStreamCreateWithPriority(&tx_http_server,
						   cudaStreamNonBlocking,
						   least_stream_priority);
		if (res_rt != cudaSuccess) {
			DOCA_LOG_ERR("Function cudaStreamCreateWithPriority error %d", res_rt);
			return EXIT_FAILURE;
		}
	}

	result = doca_gpu_mem_alloc(gpu_dev,
				    sizeof(uint32_t),
				    4096,
				    DOCA_GPU_MEM_TYPE_GPU_CPU,
				    (void **)&gpu_exit_condition,
				    (void **)&cpu_exit_condition);
	if (result != DOCA_SUCCESS || gpu_exit_condition == NULL || cpu_exit_condition == NULL) {
		DOCA_LOG_ERR("Function doca_gpu_mem_alloc returned %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}
	cpu_exit_condition[0] = 0;

	/*
	 * Some GPUs may require an initial warmup without doing any real operation.
	 */
	if (packing_enabled)
		set_packing_mode(1);

	tcp_queues.sliced_polling = sliced_io;
	result = set_dataplane_quiesce_mode(dataplane_quiesce_enabled ? 1 : 0);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to configure dataplane quiesce mode");
		return EXIT_FAILURE;
	}
	if (g_stage_trace != NULL && (dataplane_quiesce_enabled || sliced_io) &&
	    set_rx_backlog_estimate(g_stage_trace->rx_backlog) != 0)
		return EXIT_FAILURE;

	DOCA_LOG_INFO("Warm up CUDA kernels");
	DOCA_GPUNETIO_VOLATILE(*cpu_exit_condition) = 1;
	kernel_receive_tcp(rx_tcp_stream, gpu_exit_condition, &tcp_queues, app_cfg.http_server);
	if (app_cfg.http_server)
		kernel_http_server(tx_http_server, gpu_exit_condition, &tcp_queues, &http_queues);

	cudaStreamSynchronize(rx_tcp_stream);
	if (app_cfg.http_server)
		cudaStreamSynchronize(tx_http_server);
	DOCA_GPUNETIO_VOLATILE(*cpu_exit_condition) = 0;

	/* Initialize UVM inference buffer */
	if (app_cfg.http_server) {
		DOCA_LOG_INFO("Initializing UVM inference buffer");
		g_inference_ring_buf = init_inference_ring_buffer(cuda_id);
		if (g_inference_ring_buf == NULL) {
			DOCA_LOG_ERR("Failed to initialize UVM inference buffer");
			return EXIT_FAILURE;
		}
		tcp_queues.ring = g_inference_ring_buf;

		/* Set GPU-side control plane pointer */
		result = set_inference_ring_buffer_kernel(tx_http_server, g_inference_ring_buf);
		if (result != DOCA_SUCCESS) {
			DOCA_LOG_ERR("Failed to set UVM buffer in GPU: %s", doca_error_get_descr(result));
			return EXIT_FAILURE;
		}

		/*
		 * Publish the device payload plane to the RX and TX kernels. Must
		 * happen before the serving kernels launch: RX skips inference
		 * entirely while this pointer is null.
		 */
		struct inference_payload_plane *payload_plane = get_payload_plane_device();
		if (payload_plane == NULL) {
			DOCA_LOG_ERR("Device payload plane was not allocated");
			return EXIT_FAILURE;
		}
		result = set_payload_plane_kernel(tx_http_server, payload_plane);
		if (result != DOCA_SUCCESS) {
			DOCA_LOG_ERR("Failed to set payload plane in GPU: %s", doca_error_get_descr(result));
			return EXIT_FAILURE;
		}

		/* Set CPU-side inference semaphore handle for GPU notification */
		if (tcp_queues.sem_inference_cpu) {
			set_inference_semaphore_cpu(tcp_queues.sem_inference_cpu);
			DOCA_LOG_INFO("Inference semaphore passed to CPU write function");
		}

		/* Set GPU-side inference semaphore handle (GPU waits for CPU notification) */
		if (tcp_queues.sem_inference_gpu) {
			result = set_inference_semaphore_kernel(tx_http_server, tcp_queues.sem_inference_gpu);
			if (result != DOCA_SUCCESS) {
				DOCA_LOG_ERR("Failed to set inference semaphore in GPU: %s",
				             doca_error_get_descr(result));
				return EXIT_FAILURE;
			}
			DOCA_LOG_INFO("Inference semaphore GPU handle set successfully");
		}

		/* Set GPU-side request notification semaphore handle */
		if (tcp_queues.sem_request_gpu) {
			result = set_request_semaphore_kernel(tx_http_server, tcp_queues.sem_request_gpu);
			if (result != DOCA_SUCCESS) {
				DOCA_LOG_ERR("Failed to set request semaphore in GPU: %s",
				             doca_error_get_descr(result));
				return EXIT_FAILURE;
			}
			DOCA_LOG_INFO("Request semaphore GPU handle set successfully");

			set_request_semaphore_cpu(tcp_queues.sem_request_cpu);
		}

		/* Start CPU-side inference reader threads */
		inference_reader_running = true;
		for (int i = 0; i < NUM_INFERENCE_THREADS; i++) {
			struct reader_thread_args *args = malloc(sizeof(struct reader_thread_args));
			if (!args) {
				DOCA_LOG_ERR("Failed to allocate thread args for thread %d", i);
				inference_reader_running = false;
				return EXIT_FAILURE;
			}
			args->thread_id = i;
			args->context_id = i;

			if (pthread_create(&inference_reader_threads[i], NULL, simple_inference_reader, args) != 0) {
				DOCA_LOG_ERR("Failed to create inference reader thread %d", i);
				free(args);
				inference_reader_running = false;
				return EXIT_FAILURE;
			}
			DOCA_LOG_INFO("[CONTEXT_POOL] Started inference thread %d (context %d)", i, i);
		}
		DOCA_LOG_INFO("[CONTEXT_POOL] All %d inference threads started", NUM_INFERENCE_THREADS);
	}

	DOCA_LOG_INFO("Launching CUDA kernels");

	if (sliced_io) {
		DOCA_LOG_INFO("[SLICED] Main loop will submit independent RX/TX slices");
	} else {
		kernel_receive_tcp(rx_tcp_stream, gpu_exit_condition, &tcp_queues, app_cfg.http_server);
		if (app_cfg.http_server) {
			kernel_http_server(tx_http_server, gpu_exit_condition, &tcp_queues, &http_queues);
			gazsi_stage_net_launched(g_stage_trace, rx_tcp_stream, tx_http_server);
		}
	}

	/* Launch stats proxy thread to report pipeline status */
	current_lcore = rte_get_next_lcore(current_lcore, true, false);
	if (rte_eal_remote_launch((void *)stats_core, NULL, current_lcore) != 0) {
		DOCA_LOG_ERR("Remote launch failed");
		goto exit;
	}

	if (app_cfg.http_server) {
		tcp_queues.tcp_ack_pkt_pool = rte_pktmbuf_pool_create("tcp_ack_pkt_pool",
								      1023,
								      0,
								      0,
								      RTE_MBUF_DEFAULT_BUF_SIZE,
								      rte_socket_id());
		if (!tcp_queues.tcp_ack_pkt_pool) {
			DOCA_LOG_ERR("%s: failed to allocate tcp-ack packet pool", __func__);
			goto exit;
		}

		/* Start the CPU RSS threads to address new TCP connections */
		tcp_queues.lcore_idx_start = rte_get_next_lcore(current_lcore, true, false);
		for (int i = 0; i < tcp_queues.numq_cpu_rss; i++) {
			current_lcore = rte_get_next_lcore(current_lcore, true, false);
			if (rte_eal_remote_launch(tcp_cpu_rss_func, &tcp_queues, current_lcore) != 0) {
				DOCA_LOG_ERR("Remote launch failed");
				goto exit;
			}
		}
	}

	/*
	 * The reader inherited this core, where the loop below keeps waking up and
	 * preempting it. Move it to the next core, which no worker polls on.
	 */
	if (inference_reader_running) {
		current_lcore = rte_get_next_lcore(current_lcore, true, false);
		if (current_lcore < RTE_MAX_LCORE) {
			rte_cpuset_t cpus = rte_lcore_cpuset(current_lcore);

			for (int i = 0; i < NUM_INFERENCE_THREADS; i++)
				if (pthread_setaffinity_np(inference_reader_threads[i], sizeof(cpus), &cpus) == 0)
					DOCA_LOG_INFO("Core %d is dispatching batches", current_lcore);
		} else {
			DOCA_LOG_WARN("No spare core: batch dispatch shares the main core");
		}
	}

	DOCA_LOG_INFO("Waiting for termination");

	/* This loop keeps busy main thread until force_quit is set to 1 (e.g. typing ctrl+c) */
	uint64_t slot_trace_next_ns = 0;
	if (sliced_io) /* the default 50 us slack would turn each 10 us sleep into 60 */
		prctl(PR_SET_TIMERSLACK, 1UL);
	while (DOCA_GPUNETIO_VOLATILE(force_quit) == false) {
		if (sliced_io && !service_network_slices()) {
			slice_failed = true;
			DOCA_GPUNETIO_VOLATILE(force_quit) = true;
			break;
		}
		if (g_slot_trace) {
			uint64_t now_ns = get_timestamp_ns();
			if (now_ns >= slot_trace_next_ns) {
				log_slot_pressure_snapshot("periodic");
				slot_trace_next_ns = now_ns + 100000000ULL;
			}
		}
		if (g_inference_ring_buf != NULL)
			gazsi_arrivals_note(&arrivals,
			                    __atomic_load_n(&g_inference_ring_buf->pending_count, __ATOMIC_ACQUIRE),
			                    monotonic_ns());
		doca_pe_progress(pe);
		rte_delay_us_sleep(sliced_io && network_idle() ? 100 : 10);
	}
	log_slot_pressure_snapshot("shutdown");

	/*
	 * Stop order, the same in every mode: RX/TX exit, reader, trace, streams.
	 *
	 * RX/TX first, because the reader waits for them: on their streams after
	 * each batch, and in the cudaFreeHost() it ends with. The second store,
	 * under the lock, overrides a relaunch that was already under way; later
	 * ones see force_quit. The reader before anything is destroyed, because it
	 * still uses the streams; its last batch is the last row of the trace.
	 */
	DOCA_GPUNETIO_VOLATILE(*cpu_exit_condition) = 1;
	pthread_mutex_lock(&dataplane_restart_lock);
	DOCA_GPUNETIO_VOLATILE(*cpu_exit_condition) = 1;
	pthread_mutex_unlock(&dataplane_restart_lock);

	if (inference_reader_running) {
		inference_reader_running = false;
		for (int i = 0; i < NUM_INFERENCE_THREADS; i++)
			pthread_join(inference_reader_threads[i], NULL);
	}
	if (g_stage_trace != NULL) {
		if (gazsi_stage_close(g_stage_trace) == 0)
			DOCA_LOG_INFO("Stage trace written");
		else
			DOCA_LOG_ERR("Stage trace is incomplete: write failed");
		g_stage_trace = NULL;
	}

	cudaStreamSynchronize(rx_tcp_stream);
	cudaStreamDestroy(rx_tcp_stream);
	if (app_cfg.http_server) {
		cudaStreamSynchronize(tx_http_server);
		cudaStreamDestroy(tx_http_server);
	}

	doca_gpu_mem_free(gpu_dev, gpu_exit_condition);

	DOCA_LOG_INFO("GPU work ended");

	current_lcore = 0;
	RTE_LCORE_FOREACH_WORKER(current_lcore)
	{
		if (rte_eal_wait_lcore(current_lcore) < 0) {
			DOCA_LOG_ERR("Bad exit for coreid: %d", current_lcore);
			break;
		}
	}

exit:

	result = destroy_flow_queue(df_port, &tcp_queues, app_cfg.http_server, &http_queues);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Function finalize_doca_flow returned %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	result = doca_gpu_destroy(gpu_dev);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Failed to destroy GPU: %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	result = doca_pe_destroy(pe);
	if (result != DOCA_SUCCESS) {
		DOCA_LOG_ERR("Function doca_pe_destroy returned %s", doca_error_get_descr(result));
		return EXIT_FAILURE;
	}

	doca_dev_close(ddev);

	/* Stop all inference reader threads - Context Pool */
	if (inference_reader_running) {
		DOCA_LOG_INFO("[CONTEXT_POOL] Stopping all inference threads...");
		inference_reader_running = false;
		for (int i = 0; i < NUM_INFERENCE_THREADS; i++) {
			pthread_join(inference_reader_threads[i], NULL);
			DOCA_LOG_INFO("[CONTEXT_POOL] Thread %d stopped", i);
		}
		DOCA_LOG_INFO("[CONTEXT_POOL] All inference threads stopped");
	}

	/* Clean up inference ring buffer */
	if (g_inference_ring_buf) {
		free_inference_ring_buffer(g_inference_ring_buf);
		g_inference_ring_buf = NULL;
		DOCA_LOG_INFO("Inference ring buffer cleaned up");
	}

	if (tensorrt_model) {
		tensorrt_model = NULL;
	}

	if (slice_failed)
		return EXIT_FAILURE;
	DOCA_LOG_INFO("Application finished successfully");

	return EXIT_SUCCESS;
}
