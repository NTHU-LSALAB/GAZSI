/*
 * GPU Packet Processing - TCP Receiver Kernel
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <stdlib.h>
#include <string.h>

#include <cuda/atomic>
#include <doca_gpunetio_dev_buf.cuh>
#include <doca_gpunetio_dev_sem.cuh>
#include <doca_gpunetio_dev_eth_rxq.cuh>
#include "doca33_compat.cuh"  /* DOCA33-COMPAT: build only */

#include "common.h"
#include "packets.h"
#include "filters.cuh"
#include "http_post.cuh"
#include "request_parts.cuh"
#include "in_progress.cuh"
#include "ring_buffer.h"
#include "stage_trace.h"

DOCA_LOG_REGISTER(GPUNET::KernelReceiveTcp);

extern __device__ struct inference_ring_buffer *g_inference_ring_buf;
extern __device__ struct inference_payload_plane *g_payload_plane;
extern __device__ struct doca_gpu_semaphore_gpu *g_sem_request_gpu;

__device__ int g_enable_packing = 0;
__device__ int g_quiesce_for_inference = 0;
__device__ struct in_progress_set g_in_progress[IN_PROGRESS_SETS];
__device__ uint32_t g_rx_drained[MAX_QUEUES];

/* Backlog-at-resume estimate, used by the counting variants of cuda_kernel_receive_tcp only */
__device__ struct gazsi_rx_backlog g_rx_backlog[GAZSI_STAGE_MAX_RXQ];
__device__ struct gazsi_rx_backlog *g_rx_backlog_host = nullptr;
static bool rx_backlog_enabled = false;

/* One producer per queue. Preserve its stats cursor across finite launches. */
__device__ static uint32_t slice_stats_idx[MAX_QUEUES];

__device__ static struct request_parts g_request_parts[MAX_QUEUES][PARTS_SETS][PARTS_WAYS];
static_assert(MAX_RX_NUM_PKTS_HTTP <= 64, "one bit per packet of a burst");

/*
 * With multiple persistent RX blocks, an idle queue must periodically return
 * from receive_block so it can observe the global exit condition raised by a
 * different queue.  A zero timeout busy-polls forever and starves inference on
 * GPUs that cannot co-reside all RX blocks with TensorRT.
 * Keep the original zero-timeout fast path when quiescing is disabled or only
 * one RX queue is active.
 */
#define QUIESCE_RX_POLL_TIMEOUT_NS 100000

/*
 * A slice lasts this long on all queues, however many packets come: a queue that stopped
 * after its first packets would leave the next ones to the slice after this one. A receive
 * call returns when its time is over, not when a packet is there, so the time is short: it
 * is what a packet waits. The slice looks once per call if a batch starts, and leaves early.
 */
#define SLICE_RX_NS 200000
#define SLICE_RX_POLL_TIMEOUT_NS 5000

static
__device__ enum http_page_get get_http_page_type(const uint8_t *payload)
{
	/* inference (hot path first) */
	if (payload[5] == 'i' && payload[6] == 'n' && payload[7] == 'f' && payload[8] == 'e' &&
	    payload[9] == 'r' && payload[10] == 'e' && payload[11] == 'n' && payload[12] == 'c' &&
	    payload[13] == 'e' && (payload[14] == ' ' || payload[14] == '?'))
		return HTTP_GET_INFERENCE;
	/* index */
	if (payload[5] == 'i' && payload[6] == 'n' && payload[7] == 'd' && payload[8] == 'e' &&
	    payload[9] == 'x' && payload[10] == '.')
		return HTTP_GET_INDEX;
	/* contacts */
	if (payload[5] == 'c' && payload[6] == 'o' && payload[7] == 'n' && payload[8] == 't' &&
	    payload[9] == 'a' && payload[10] == 'c' && payload[11] == 't' && payload[12] == 's' &&
	    payload[13] == '.')
		return HTTP_GET_CONTACTS;
	return HTTP_GET_NOT_FOUND;
}


static __device__ uint32_t conn_hash_from_hdr(const struct eth_ip_tcp_hdr *hdr)
{
	uint32_t h = hdr->l3_hdr.src_addr ^ hdr->l3_hdr.dst_addr;
	h ^= (uint32_t)hdr->l4_hdr.src_port ^ (uint32_t)hdr->l4_hdr.dst_port;
	h ^= (h >> 16);
	return h;
}

static __device__ int extract_url_param(const uint8_t *payload, uint32_t payload_len,
                                         char *dst, uint32_t dst_offset, uint32_t dst_max)
{
	int param_start = -1;
	if (payload_len > 18 &&
	    payload[15] == '?' && payload[16] == 'd' && payload[17] == '=') {
		param_start = 18;
	} else {
		/*
		 * The probe reads i+1 and i+2, so it must stop 2 bytes before the
		 * end of the payload or it reads past it.
		 */
		for (int i = 5; i + 2 < (int)payload_len && i < 1024; i++) {
			if (payload[i] == '?' && payload[i+1] == 'd' && payload[i+2] == '=') {
				param_start = i + 3;
				break;
			}
		}
	}
	if (param_start < 0)
		return 0;

	int len = 0, j = param_start, end = (int)payload_len;
	for (; j < end && len < PROMPT_USED_MAX && (dst_offset + len) < dst_max; j++) {
		uint8_t c = payload[j];
		if (c == ' ' || c == '&' || c == '\r' || c == '\n')
			break;
		if (c == '+') {
			dst[dst_offset + len++] = ' ';
		} else if (c == '%') {
			/* '0' stands for what the packet no longer holds */
			uint8_t hi = j + 1 < end ? payload[j+1] : '0', lo = j + 2 < end ? payload[j+2] : '0';
			int h = (hi >= '0' && hi <= '9') ? hi - '0' :
			        (hi >= 'a' && hi <= 'f') ? hi - 'a' + 10 :
			        (hi >= 'A' && hi <= 'F') ? hi - 'A' + 10 : -1;
			int l = (lo >= '0' && lo <= '9') ? lo - '0' :
			        (lo >= 'a' && lo <= 'f') ? lo - 'a' + 10 :
			        (lo >= 'A' && lo <= 'F') ? lo - 'A' + 10 : -1;
			if (h < 0 || l < 0) {
				dst[dst_offset + len++] = '%'; /* not an escape: text */
				continue;
			}
			if (j + 2 >= end) {
				j = end;
				break;
			}
			dst[dst_offset + len++] = (char)((h << 4) | l);
			j += 2;
		} else {
			dst[dst_offset + len++] = (char)c;
		}
	}
	/* The packet ends before the text does: leave out a UTF-8 character that is not all there */
	if (j >= end) {
		int have = 1;
		while (have < 4 && have < len && (dst[dst_offset + len - have] & 0xC0) == 0x80)
			have++;
		uint8_t lead = len > 0 ? (uint8_t)dst[dst_offset + len - have] : 0;
		if (have < (lead < 0xC0 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4))
			len -= have;
	}
	dst[dst_offset + len] = '\0';
	return len;
}

/* Returns what acknowledges the request, as it goes into the packet */
static __device__ uint32_t store_routing_context(struct inference_ring_slot *slot,
                                              const struct eth_ip_tcp_hdr *hdr)
{
	((uint16_t *)slot->eth_src_addr_bytes)[0] = ((uint16_t *)hdr->l2_hdr.d_addr_bytes)[0];
	((uint16_t *)slot->eth_src_addr_bytes)[1] = ((uint16_t *)hdr->l2_hdr.d_addr_bytes)[1];
	((uint16_t *)slot->eth_src_addr_bytes)[2] = ((uint16_t *)hdr->l2_hdr.d_addr_bytes)[2];
	((uint16_t *)slot->eth_dst_addr_bytes)[0] = ((uint16_t *)hdr->l2_hdr.s_addr_bytes)[0];
	((uint16_t *)slot->eth_dst_addr_bytes)[1] = ((uint16_t *)hdr->l2_hdr.s_addr_bytes)[1];
	((uint16_t *)slot->eth_dst_addr_bytes)[2] = ((uint16_t *)hdr->l2_hdr.s_addr_bytes)[2];
	slot->ip_src_addr = hdr->l3_hdr.dst_addr;
	slot->ip_dst_addr = hdr->l3_hdr.src_addr;
	slot->ip_total_length = hdr->l3_hdr.total_length;
	slot->tcp_src_port = hdr->l4_hdr.dst_port;
	slot->tcp_dst_port = hdr->l4_hdr.src_port;
	slot->tcp_dt_off = hdr->l4_hdr.dt_off;

	uint32_t client_data_len = BYTE_SWAP16(hdr->l3_hdr.total_length)
	                         - sizeof(struct ipv4_hdr) - ((hdr->l4_hdr.dt_off >> 4) * 4);
	slot->tcp_sent_seq = hdr->l4_hdr.recv_ack;
	uint32_t ack = BYTE_SWAP32(BYTE_SWAP32(hdr->l4_hdr.sent_seq) + client_data_len);
	slot->tcp_recv_ack = ack;
	return ack;
}

static __device__ void publish_slot(struct inference_ring_buffer *ring, int slot_idx)
{
	struct inference_ring_slot *slot = &ring->slots[slot_idx];
	cuda::atomic_ref<uint32_t, cuda::thread_scope_system>
		pending_ref(*(uint32_t*)&ring->pending_count);
	cuda::atomic_ref<uint32_t, cuda::thread_scope_system>
		ready_ref(*(uint32_t*)&slot->ready);

	pending_ref.fetch_add(1, cuda::memory_order_relaxed);
	ready_ref.store(UVM_STATUS_PARAM_READY, cuda::memory_order_relaxed);
	gpu_iq_push(&ring->request_queue, slot_idx); /* releases all of it */
}

static __device__ void release_slot(struct inference_ring_buffer *ring, int slot_idx)
{
	struct inference_ring_slot *slot = &ring->slots[slot_idx];
	cuda::atomic_ref<uint32_t, cuda::thread_scope_system>
		ready_ref(*(uint32_t*)&slot->ready);
	ready_ref.store(UVM_STATUS_FREE, cuda::memory_order_relaxed);
	gpu_iq_push(&g_payload_plane->free_pool, slot_idx);
#ifdef GAZSI_SLOT_STATS
	atomicSub((unsigned int *)&ring->occupied_slots, 1U);
#endif
}

/* Let the TX kernel answer without an inference */
static __device__ void send_without_inference(int slot_idx, enum http_page_get type)
{
	struct inference_ring_slot *slot = &g_inference_ring_buf->slots[slot_idx];
	cuda::atomic_ref<uint32_t, cuda::thread_scope_system>
		ready_ref(*(uint32_t*)&slot->ready);

	slot->http_page_type = (uint8_t)type;
	ready_ref.store(UVM_STATUS_RESULT_READY, cuda::memory_order_relaxed);
	gpu_iq_push(&g_inference_ring_buf->reject_queue, slot_idx);
}

/* admit_request() when there is no slot to publish */
#define ADMIT_NO_SLOT    (-1)
#define ADMIT_INCOMPLETE (-2)
#define ADMIT_DONE       (-3) /* refused, a repeat, or nothing to infer */

/*
 * Put a GET or POST request in a slot. hdr is of its last packet. Returns the slot to
 * publish, or one of the above: no slot is kept then, a refused POST has its own way out.
 */
static __device__ int admit_request(const struct eth_ip_tcp_hdr *hdr, const uint8_t *payload, uint32_t payload_len, bool post)
{
	uint64_t request_id = 0;
	int slot_idx = gpu_alloc_ring_slot(g_inference_ring_buf, g_payload_plane, &request_id);
	if (slot_idx < 0)
		return ADMIT_NO_SLOT;

	struct inference_ring_slot *slot = &g_inference_ring_buf->slots[slot_idx];
	char *request = g_payload_plane->slots[slot_idx].request;
	slot->t0_gpu_received = clock64();
	uint32_t ack = store_routing_context(slot, hdr);
	enum http_page_get type = post ? HTTP_GET_INFERENCE : get_http_page_type(payload);
	slot->http_page_type = (uint8_t)type;
	slot->len = 0;
	slot->record_count = 0;
	if (type != HTTP_GET_INFERENCE) { /* only a page, with or without parameters */
		send_without_inference(slot_idx, type);
		return ADMIT_DONE;
	}

	/* Request bytes land in device memory and stay there */
	int plen = post ? parse_post((const char *)payload, payload_len, request)
			: extract_url_param(payload, payload_len, request, 0, GAZSI_REQUEST_BYTES - 1);
	if (plen > 0) {
		const struct request_id id = {hdr->l3_hdr.src_addr, hdr->l3_hdr.dst_addr,
					      hdr->l4_hdr.src_port, hdr->l4_hdr.dst_port, ack};
		if (!request_begins(&id, blockIdx.x)) {
			release_slot(g_inference_ring_buf, slot_idx);
			return ADMIT_DONE;
		}
		slot->len = plen;
		slot->record_count = 1;
		slot->directory[0].offset = 0;
		slot->directory[0].length = plen;
		slot->directory[0].tcp_sent_seq = hdr->l4_hdr.recv_ack;
		slot->directory[0].tcp_recv_ack = ack;
		return slot_idx;
	}
	if (plen < 0 || !post) { /* a GET without text is refused like a POST without */
		slot->len = post ? -plen : 400;
		send_without_inference(slot_idx, HTTP_REJECTED);
		return ADMIT_DONE;
	}
	release_slot(g_inference_ring_buf, slot_idx);
	return ADMIT_INCOMPLETE;
}

/* Tell the client what has arrived. Without a free slot its next retransmission asks again */
static __device__ void send_ack(const struct eth_ip_tcp_hdr *hdr, uint32_t ack)
{
	uint64_t request_id = 0;
	int slot_idx = gpu_alloc_ring_slot(g_inference_ring_buf, g_payload_plane, &request_id);

	if (slot_idx < 0)
		return;
	store_routing_context(&g_inference_ring_buf->slots[slot_idx], hdr);
	g_inference_ring_buf->slots[slot_idx].tcp_recv_ack = BYTE_SWAP32(ack);
	send_without_inference(slot_idx, HTTP_ACK_ONLY);
}

static __device__ uint64_t gpu_time_ns(void)
{
	uint64_t ns;

	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns)); /* the same for all kernels */
	return ns;
}

/* What the CPU noted of a connection: its first sequence number, 0 if there is no note */
static __device__ uint32_t conn_first_seq(uint32_t src_addr, uint32_t dst_addr, uint16_t src_port, uint16_t dst_port,
					  bool *closed)
{
	uint64_t key = conn_open_key(src_addr, src_port, dst_port);
	struct conn_open *note = conn_open_note(g_inference_ring_buf->conn_opens, key);
	cuda::atomic_ref<uint64_t, cuda::thread_scope_system> key_ref(note->key), start_ref(note->start);
	cuda::atomic_ref<uint32_t, cuda::thread_scope_system> closed_ref(note->closed);

	*closed = false;
	if (key_ref.load(cuda::memory_order_acquire) != key)
		return 0;
	uint64_t start = start_ref.load(cuda::memory_order_acquire);
	bool over = closed_ref.load(cuda::memory_order_acquire) != 0;
	if (key_ref.load(cuda::memory_order_acquire) != key || start >> 32 != dst_addr)
		return 0; /* changed meanwhile */
	*closed = over;
	return (uint32_t)start;
}

/* Free the entries of a full set whose connection has ended */
static __device__ bool drop_closed_parts(struct request_parts *set)
{
	bool dropped = false, closed;

	for (int i = 0; i < PARTS_WAYS; i++) {
		struct request_parts *e = &set[i];
		uint32_t first = conn_first_seq(e->src_addr, e->dst_addr, e->src_port, e->dst_port, &closed);
		if (closed || (first && e->first && e->first != first)) {
			e->len = 0;
			dropped = true;
		}
	}
	return dropped;
}

/*
 * Go through the packets of a burst that are not a request by themselves, one bit each in
 * packets, in order of arrival. A thread takes the connections of its own set. Returns
 * true when a request was published.
 */
static __device__ bool join_request_parts(struct doca_gpu_eth_rxq *rxq, uint64_t rx_buf_idx, uint64_t packets)
{
	struct request_parts *set = g_request_parts[blockIdx.x][threadIdx.x];
	struct eth_ip_tcp_hdr *hdr, *last[PARTS_WAYS] = {};
	uint8_t *payload;
	uint64_t now = gpu_time_ns();
	bool published = false;

	for (; packets; packets &= packets - 1) {
		raw_to_tcp(GAZSI_RXQ_PKT_ADDR(rxq, rx_buf_idx + __ffsll(packets) - 1), &hdr, &payload);
		if (parts_set(hdr) != threadIdx.x)
			continue;

		int added, len = tcp_payload_len(hdr);
		bool closed;
		uint32_t first = conn_first_seq(hdr->l3_hdr.src_addr, hdr->l3_hdr.dst_addr,
						hdr->l4_hdr.src_port, hdr->l4_hdr.dst_port, &closed);
		struct request_parts *e = parts_add(set, hdr, (const char *)payload, len, first, now, &added);
		if (!e && parts_is_start((const char *)payload, len) && drop_closed_parts(set))
			e = parts_add(set, hdr, (const char *)payload, len, first, now, &added);
		wipe_packet_32b(payload);
		if (!e)
			continue;
		last[e - set] = hdr;
		if (added == 0)
			continue;
		if (!parts_is_start(e->data, e->len)) {
			e->len = 0;
			continue;
		}
		if (!parts_ready(e))
			continue;

		int slot_idx = admit_request(hdr, (const uint8_t *)e->data, e->len, e->data[0] == 'P');
		if (slot_idx == ADMIT_NO_SLOT) {
			e->len -= added; /* not acknowledged, so it comes again */
			continue;
		}
		e->len = 0;
		if (slot_idx >= 0) {
			publish_slot(g_inference_ring_buf, slot_idx);
			published = true;
		}
	}
	for (int i = 0; i < PARTS_WAYS; i++)
		if (last[i] && set[i].len > 0 && parts_is_sure(&set[i]))
			send_ack(last[i], set[i].start + set[i].len);
	return published;
}

/*
 * kBacklog adds the backlog estimate of a GAZSI_STAGE_TRACE run. It is a
 * template so that the kernel launched otherwise is unchanged, instruction for
 * instruction; keep kBacklog code inside `if constexpr`, state included.
 */
template <bool kBacklog, bool kSliced = false>
__global__ void cuda_kernel_receive_tcp(uint32_t *exit_cond,
					struct doca_gpu_eth_rxq *rxq0, struct doca_gpu_eth_rxq *rxq1, struct doca_gpu_eth_rxq *rxq2, struct doca_gpu_eth_rxq *rxq3,
					int sem_num,
					struct doca_gpu_semaphore_gpu *sem_stats0, struct doca_gpu_semaphore_gpu *sem_stats1, struct doca_gpu_semaphore_gpu *sem_stats2, struct doca_gpu_semaphore_gpu *sem_stats3,
					struct doca_gpu_semaphore_gpu *sem_http0, struct doca_gpu_semaphore_gpu *sem_http1, struct doca_gpu_semaphore_gpu *sem_http2, struct doca_gpu_semaphore_gpu *sem_http3,
					bool http_server)
{
	__shared__ uint32_t rx_pkt_num;
	__shared__ uint64_t rx_buf_idx;
	__shared__ struct stats_tcp stats_sh;

	__shared__ int pending_slots[64];
	__shared__ uint32_t pending_hashes[64];
	__shared__ int pending_count;
	__shared__ int quiesce_requested;
	__shared__ unsigned long long parts; /* packets of the burst that are not a whole request */

	doca_error_t ret;
	struct doca_gpu_eth_rxq *rxq = NULL;
	struct doca_gpu_semaphore_gpu *sem_stats = NULL;
	struct doca_gpu_buf *buf_ptr;
	struct stats_tcp stats_thread;
	struct stats_tcp *stats_global;
	struct eth_ip_tcp_hdr *hdr;
	uintptr_t buf_addr;
	uint64_t buf_idx = 0;
	uint32_t laneId = threadIdx.x % WARP_SIZE;
	uint32_t sem_stats_idx = 0;
	uint8_t *payload;
	uint32_t max_pkts;
	uint64_t timeout_ns;

	max_pkts = MAX_RX_NUM_PKTS_HTTP;
	timeout_ns = kSliced ? SLICE_RX_POLL_TIMEOUT_NS
		: (g_quiesce_for_inference && gridDim.x > 1) ? QUIESCE_RX_POLL_TIMEOUT_NS
		: MAX_RX_TIMEOUT_NS_HTTP;

	if (blockIdx.x == 0) {
		rxq = rxq0;
		sem_stats = sem_stats0;
	} else if (blockIdx.x == 1) {
		rxq = rxq1;
		sem_stats = sem_stats1;
	} else if (blockIdx.x == 2) {
		rxq = rxq2;
		sem_stats = sem_stats2;
	} else if (blockIdx.x == 3) {
		rxq = rxq3;
		sem_stats = sem_stats3;
	} else {
		return;
	}

	if (threadIdx.x == 0) {
		if constexpr (kSliced)
			sem_stats_idx = slice_stats_idx[blockIdx.x];
		DOCA_GPUNETIO_VOLATILE(stats_sh.http) = 0;
		DOCA_GPUNETIO_VOLATILE(stats_sh.http_head) = 0;
		DOCA_GPUNETIO_VOLATILE(stats_sh.http_get) = 0;
		DOCA_GPUNETIO_VOLATILE(stats_sh.http_post) = 0;
		DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_syn) = 0;
		DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_fin) = 0;
		DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_ack) = 0;
		DOCA_GPUNETIO_VOLATILE(stats_sh.others) = 0;
		pending_count = 0;
	}
	if constexpr (kBacklog) {
		if (threadIdx.x == 0)
			g_rx_backlog[blockIdx.x] = g_rx_backlog_host[blockIdx.x]; /* the host starts a new count with 0 */
	}
	__syncthreads();

	const uint64_t slice_end_ns = kSliced && threadIdx.x == 0 ? gpu_time_ns() + SLICE_RX_NS : 0;

	for (unsigned int poll = 0; ; ++poll) {
		if constexpr (kSliced) {
			/* Thread 0 decides for all: they must enter receive_block together. */
			if (__syncthreads_or(threadIdx.x == 0 &&
					     (DOCA_GPUNETIO_VOLATILE(*exit_cond) ||
					      (poll > 0 && (g_inference_ring_buf->rx_leave ||
							    gpu_time_ns() >= slice_end_ns)))))
				break;
		} else if (DOCA_GPUNETIO_VOLATILE(*exit_cond) != 0) {
			break;
		}
		if (threadIdx.x == 0) {
			quiesce_requested = 0;
			parts = 0;
		}
		__syncthreads();

		stats_thread.http = 0;
		stats_thread.http_head = 0;
		stats_thread.http_get = 0;
		stats_thread.http_post = 0;
		stats_thread.tcp_syn = 0;
		stats_thread.tcp_fin = 0;
		stats_thread.tcp_ack = 0;
		stats_thread.others = 0;

		ret = doca_gpu_dev_eth_rxq_receive_block(rxq, max_pkts, timeout_ns, &rx_pkt_num, &rx_buf_idx);
		/* If any thread returns receive error, the whole execution stops */
		if (ret != DOCA_SUCCESS) {
			if (threadIdx.x == 0) {
				/*
				 * printf in CUDA kernel may be a good idea only to report critical errors or debugging.
				 * If application prints this message on the console, something bad happened and
				 * applications needs to exit
				 */
				printf("Receive TCP kernel error %d Block %d rxpkts %d error %d\n", ret, blockIdx.x, rx_pkt_num, ret);
				DOCA_GPUNETIO_VOLATILE(*exit_cond) = 1;
			}
			break;
		}

		if constexpr (kBacklog) {
			if (threadIdx.x == 0)
				gazsi_rx_backlog_add(&g_rx_backlog[blockIdx.x], &g_rx_backlog_host[blockIdx.x],
						     rx_pkt_num, max_pkts);
		}

		if (rx_pkt_num == 0) {
			if (threadIdx.x == 0)
				rx_queue_drained(blockIdx.x);
			continue;
		}

		buf_idx = threadIdx.x;
		while (buf_idx < rx_pkt_num) {
			/*
			 * DOCA33-COMPAT: 3.3 returns the packet address directly,
			 * replacing the 2.x get_buf + buf_get_addr pair.
			 */
			buf_addr = GAZSI_RXQ_PKT_ADDR(rxq, rx_buf_idx + buf_idx);
			if (buf_addr == 0) {
				printf("TCP Error null pkt addr block %d thread %d\n", blockIdx.x, threadIdx.x);
				DOCA_GPUNETIO_VOLATILE(*exit_cond) = 1;
				break;
			}

			raw_to_tcp(buf_addr, &hdr, &payload);

			bool is_http_get = filter_is_http_get(payload);
			bool is_http_post = !is_http_get && filter_is_http_post(payload);
			bool is_part = false;
			if (is_http_get || is_http_post) {
				int slot_idx = ADMIT_DONE;
				if (http_server && g_inference_ring_buf != nullptr && g_payload_plane != nullptr) {
					int payload_len = tcp_payload_len(hdr);
					if (is_http_get && !parts_get_ends(payload, payload_len))
						slot_idx = ADMIT_INCOMPLETE;
					else
						slot_idx = admit_request(hdr, payload, payload_len, is_http_post);
					is_part = slot_idx == ADMIT_INCOMPLETE;
				}
				if (slot_idx >= 0) {
					int pi = g_enable_packing ? atomicAdd(&pending_count, 1) : 64;
					if (pi < 64) {
						pending_slots[pi] = slot_idx;
						pending_hashes[pi] = conn_hash_from_hdr(hdr);
					} else {
						publish_slot(g_inference_ring_buf, slot_idx);
						if (g_quiesce_for_inference)
							atomicExch(&quiesce_requested, 1);
					}
				}
				if (is_http_get)
					stats_thread.http_get++;
				else
					stats_thread.http_post++;
			}
			else if (filter_is_http_head(payload))
				stats_thread.http_head++;
			else if (filter_is_http(payload))
				stats_thread.http++;
			else if(filter_is_tcp_fin(&(hdr->l4_hdr)))
				stats_thread.tcp_fin++;
			else if(filter_is_tcp_syn(&(hdr->l4_hdr)))
				stats_thread.tcp_syn++;
			else if(filter_is_tcp_ack(&(hdr->l4_hdr))) {
				stats_thread.tcp_ack++;
			}
			else
				stats_thread.others++;

			if (!is_http_get && !is_http_post)
				is_part = http_server && g_inference_ring_buf != nullptr && g_payload_plane != nullptr &&
					  tcp_payload_len(hdr) > 0;

			/* TCP header may vary so a newer smaller packet may not overvwrite old longer packet */
			if (is_part)
				atomicOr(&parts, 1ULL << buf_idx); /* wiped once it is copied */
			else
				wipe_packet_32b(payload);
			buf_idx += blockDim.x;
		}

		/* Phase 2: thread 0 merges same-connection slots, then publishes all */
		if (g_enable_packing) {
			__syncthreads();
			if (threadIdx.x == 0) {
				int n = pending_count;
				if (n > 64) n = 64;
				int i = 0;
				while (i < n) {
					int base = pending_slots[i];
					uint32_t base_hash = pending_hashes[i];
					struct inference_ring_slot *bs = &g_inference_ring_buf->slots[base];
					struct inference_payload_slot *bp = &g_payload_plane->slots[base];
					int j = i + 1;
					while (j < n && pending_hashes[j] == base_hash
					       && bs->record_count < MAX_RECORDS_PER_SLOT) {
						struct inference_ring_slot *src = &g_inference_ring_buf->slots[pending_slots[j]];
						struct inference_payload_slot *sp = &g_payload_plane->slots[pending_slots[j]];
						uint32_t dst_off = bs->len;
						uint32_t src_len = src->directory[0].length;
						if (dst_off + src_len + 1 > GAZSI_REQUEST_BYTES)
							break;
						/* Device-to-device copy inside the payload plane */
						for (uint32_t k = 0; k < src_len; k++)
							bp->request[dst_off + k] = sp->request[k];
						bp->request[dst_off + src_len] = '\0';
						uint32_t rec = bs->record_count;
						bs->directory[rec].offset = dst_off;
						bs->directory[rec].length = src_len;
						bs->directory[rec].tcp_sent_seq = src->tcp_sent_seq;
						bs->directory[rec].tcp_recv_ack = src->tcp_recv_ack;
						bs->record_count = rec + 1;
						bs->len = dst_off + src_len + 1;
						release_slot(g_inference_ring_buf, pending_slots[j]);
						j++;
					}
					publish_slot(g_inference_ring_buf, base);
					if (g_quiesce_for_inference)
						atomicExch(&quiesce_requested, 1);
					i = j;
				}
				pending_count = 0;
			}
			__syncthreads();
		}

#pragma unroll
		for (int offset = 16; offset > 0; offset /= 2) {
			stats_thread.http += __shfl_down_sync(WARP_FULL_MASK, stats_thread.http, offset);
			stats_thread.http_head += __shfl_down_sync(WARP_FULL_MASK, stats_thread.http_head, offset);
			stats_thread.http_get += __shfl_down_sync(WARP_FULL_MASK, stats_thread.http_get, offset);
			stats_thread.http_post += __shfl_down_sync(WARP_FULL_MASK, stats_thread.http_post, offset);
			stats_thread.tcp_syn += __shfl_down_sync(WARP_FULL_MASK, stats_thread.tcp_syn, offset);
			stats_thread.tcp_fin += __shfl_down_sync(WARP_FULL_MASK, stats_thread.tcp_fin, offset);
			stats_thread.tcp_ack += __shfl_down_sync(WARP_FULL_MASK, stats_thread.tcp_ack, offset);
			stats_thread.others += __shfl_down_sync(WARP_FULL_MASK, stats_thread.others, offset);

			__syncwarp();
		}

		if (laneId == 0) {
			atomicAdd(&(stats_sh.http), stats_thread.http);
			atomicAdd(&(stats_sh.http_head), stats_thread.http_head);
			atomicAdd(&(stats_sh.http_get), stats_thread.http_get);
			atomicAdd(&(stats_sh.http_post), stats_thread.http_post);
			atomicAdd(&(stats_sh.tcp_syn), stats_thread.tcp_syn);
			atomicAdd(&(stats_sh.tcp_fin), stats_thread.tcp_fin);
			atomicAdd(&(stats_sh.tcp_ack), stats_thread.tcp_ack);
			atomicAdd(&(stats_sh.others), stats_thread.others);
		}
		__syncthreads();

		if (parts != 0 && threadIdx.x < PARTS_SETS && join_request_parts(rxq, rx_buf_idx, parts) &&
		    g_quiesce_for_inference)
			atomicExch(&quiesce_requested, 1);

		__syncthreads(); /* every packet of the burst has been handled */
		if (threadIdx.x == 0 && rx_pkt_num < max_pkts)
			rx_queue_drained(blockIdx.x);

		if (threadIdx.x == 0 && rx_pkt_num > 0) {
			ret = doca_gpu_dev_semaphore_get_custom_info_addr(sem_stats, sem_stats_idx, (void **)&stats_global);
			if (ret != DOCA_SUCCESS) {
				printf("TCP Error %d doca_gpu_dev_semaphore_get_custom_info_addr block %d thread %d\n", ret, blockIdx.x, threadIdx.x);
				DOCA_GPUNETIO_VOLATILE(*exit_cond) = 1; /* all threads leave at the next poll */
			} else {
				DOCA_GPUNETIO_VOLATILE(stats_global->http) = DOCA_GPUNETIO_VOLATILE(stats_sh.http);
				DOCA_GPUNETIO_VOLATILE(stats_global->http_head) = DOCA_GPUNETIO_VOLATILE(stats_sh.http_head);
				DOCA_GPUNETIO_VOLATILE(stats_global->http_get) = DOCA_GPUNETIO_VOLATILE(stats_sh.http_get);
				DOCA_GPUNETIO_VOLATILE(stats_global->http_post) = DOCA_GPUNETIO_VOLATILE(stats_sh.http_post);
				DOCA_GPUNETIO_VOLATILE(stats_global->tcp_syn) = DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_syn);
				DOCA_GPUNETIO_VOLATILE(stats_global->tcp_fin) = DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_fin);
				DOCA_GPUNETIO_VOLATILE(stats_global->tcp_ack) = DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_ack);
				DOCA_GPUNETIO_VOLATILE(stats_global->others) = DOCA_GPUNETIO_VOLATILE(stats_sh.others);
				DOCA_GPUNETIO_VOLATILE(stats_global->total) = rx_pkt_num;

				__threadfence_system();
				doca_gpu_dev_semaphore_set_status(sem_stats, sem_stats_idx, DOCA_GPU_SEMAPHORE_STATUS_READY);
			}

			sem_stats_idx = (sem_stats_idx + 1) % sem_num;
			if constexpr (kSliced)
				slice_stats_idx[blockIdx.x] = sem_stats_idx;

			DOCA_GPUNETIO_VOLATILE(stats_sh.http) = 0;
			DOCA_GPUNETIO_VOLATILE(stats_sh.http_head) = 0;
			DOCA_GPUNETIO_VOLATILE(stats_sh.http_get) = 0;
			DOCA_GPUNETIO_VOLATILE(stats_sh.http_post) = 0;
			DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_syn) = 0;
			DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_fin) = 0;
			DOCA_GPUNETIO_VOLATILE(stats_sh.tcp_ack) = 0;
			DOCA_GPUNETIO_VOLATILE(stats_sh.others) = 0;
		}

		__syncthreads();
		if (g_quiesce_for_inference && quiesce_requested) {
			if (threadIdx.x == 0) {
				DOCA_GPUNETIO_VOLATILE(*exit_cond) = 1;
				__threadfence_system();
			}
			__syncthreads();
			break;
		}
	}
}

extern "C" {

doca_error_t kernel_receive_tcp(cudaStream_t stream, uint32_t *exit_cond, struct rxq_tcp_queues *tcp_queues, bool http_server)
{
	cudaError_t result = cudaSuccess;

	if (exit_cond == 0 || tcp_queues == NULL || tcp_queues->numq == 0) {
		DOCA_LOG_ERR("kernel_receive_tcp invalid input values");
		return DOCA_ERROR_INVALID_VALUE;
	}

	/* Check no previous CUDA errors */
	result = cudaGetLastError();
	if (cudaSuccess != result) {
		DOCA_LOG_ERR("[%s:%d] cuda failed with %s \n", __FILE__, __LINE__, cudaGetErrorString(result));
		return DOCA_ERROR_BAD_STATE;
	}

	auto rx_kernel = rx_backlog_enabled ? cuda_kernel_receive_tcp<true> : cuda_kernel_receive_tcp<false>;
	if (tcp_queues->sliced_polling)
		rx_kernel = rx_backlog_enabled ? cuda_kernel_receive_tcp<true, true> : cuda_kernel_receive_tcp<false, true>;

	/* Assume MAX_QUEUES == 4 */
	rx_kernel<<<tcp_queues->numq, CUDA_THREADS, 0, stream>>>(exit_cond,
										tcp_queues->eth_rxq_gpu[0], tcp_queues->eth_rxq_gpu[1], tcp_queues->eth_rxq_gpu[2], tcp_queues->eth_rxq_gpu[3],
										tcp_queues->nums,
										tcp_queues->sem_gpu[0], tcp_queues->sem_gpu[1], tcp_queues->sem_gpu[2], tcp_queues->sem_gpu[3],
										tcp_queues->sem_http_gpu[0], tcp_queues->sem_http_gpu[1], tcp_queues->sem_http_gpu[2], tcp_queues->sem_http_gpu[3],
										http_server);

	result = cudaGetLastError();
	if (cudaSuccess != result) {
		DOCA_LOG_ERR("[%s:%d] cuda failed with %s \n", __FILE__, __LINE__, cudaGetErrorString(result));
		return DOCA_ERROR_BAD_STATE;
	}

	return DOCA_SUCCESS;
}

doca_error_t set_packing_mode(int enable)
{
	cudaError_t err = cudaMemcpyToSymbol(g_enable_packing, &enable, sizeof(int));
	if (err != cudaSuccess) {
		DOCA_LOG_ERR("Failed to set packing mode: %s", cudaGetErrorString(err));
		return DOCA_ERROR_DRIVER;
	}
	DOCA_LOG_INFO("Packing mode %s", enable ? "enabled" : "disabled");
	return DOCA_SUCCESS;
}

int set_rx_backlog_estimate(struct gazsi_rx_backlog *host_mapped)
{
	struct gazsi_rx_backlog *dev;
	cudaError_t err = cudaHostGetDevicePointer((void **)&dev, host_mapped, 0);

	if (err == cudaSuccess)
		err = cudaMemcpyToSymbol(g_rx_backlog_host, &dev, sizeof(dev));
	if (err != cudaSuccess) {
		DOCA_LOG_ERR("Failed to enable the RX backlog estimate: %s", cudaGetErrorString(err));
		return -1;
	}
	rx_backlog_enabled = true;
	DOCA_LOG_INFO("RX backlog-at-resume estimate enabled (explanatory run only)");
	return 0;
}

doca_error_t set_dataplane_quiesce_mode(int enable)
{
	cudaError_t err = cudaMemcpyToSymbol(g_quiesce_for_inference, &enable, sizeof(int));
	if (err != cudaSuccess) {
		DOCA_LOG_ERR("Failed to set dataplane quiesce mode: %s", cudaGetErrorString(err));
		return DOCA_ERROR_DRIVER;
	}
	DOCA_LOG_INFO("Dataplane quiesce mode %s", enable ? "enabled" : "disabled");
	return DOCA_SUCCESS;
}

} /* extern C */
