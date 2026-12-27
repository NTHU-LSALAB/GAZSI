/*
 * GPU Packet Processing - Requests in progress
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * The response acknowledges the request. A client that has to wait longer than its
 * retransmission timeout sends the request again, and the model must not run twice for it.
 * Such a repeat is dropped without an acknowledgment: if the response gets lost, the client
 * asks again and is answered again.
 *
 * A repeat may wait in the receive queue while the model runs and be read after the response
 * has left. The note of a request therefore stays until its queue has been empty once since
 * the response: a repeat that comes later is from a client that did not get the response.
 *
 * Only a request that is known to be here is dropped. When a set is full or stays locked,
 * the request is taken: at worst it is answered twice, as without this check.
 */

#ifndef GAZSI_IN_PROGRESS_CUH
#define GAZSI_IN_PROGRESS_CUH

#include <stdint.h>

#define IN_PROGRESS_SETS  1024 /* four times the ring slots, so four requests rarely meet in one */
#define IN_PROGRESS_WAYS  4
#define IN_PROGRESS_TRIES 1000

/* As in the packets of the client; end is what acknowledges the whole request */
struct request_id {
	uint32_t client_addr, server_addr;
	uint16_t client_port, server_port; /* client_port 0: no request */
	uint32_t end;
};

struct in_progress_note {
	struct request_id id;
	uint16_t queue, answered;
	uint32_t drained; /* g_rx_drained[queue] when the response was sent */
};

struct in_progress_set {
	uint32_t locked;
	struct in_progress_note notes[IN_PROGRESS_WAYS];
};

extern __device__ struct in_progress_set g_in_progress[IN_PROGRESS_SETS];
extern __device__ uint32_t g_rx_drained[]; /* how often a receive queue was found empty */

static __device__ bool same_request(const struct request_id *a, const struct request_id *b)
{
	return a->client_addr == b->client_addr && a->server_addr == b->server_addr &&
	       a->client_port == b->client_port && a->server_port == b->server_port && a->end == b->end;
}

static __device__ struct in_progress_set *in_progress_set_of(const struct request_id *id)
{
	uint32_t h = (id->client_addr * 31 + id->server_addr) ^ ((uint32_t)id->client_port << 16 | id->server_port);

	/* Ports in network order differ in the upper bits, which a product alone leaves up there */
	h = (h ^ h >> 16) * 0x9E3779B1u;
	return &g_in_progress[(h ^ h >> 15) % IN_PROGRESS_SETS];
}

static __device__ bool in_progress_lock(struct in_progress_set *set)
{
	cuda::atomic_ref<uint32_t, cuda::thread_scope_device> locked(set->locked);

	return locked.exchange(1, cuda::memory_order_acquire) == 0;
}

static __device__ void in_progress_unlock(struct in_progress_set *set)
{
	cuda::atomic_ref<uint32_t, cuda::thread_scope_device> locked(set->locked);

	locked.store(0, cuda::memory_order_release);
}

static __device__ uint32_t rx_drained(int queue)
{
	cuda::atomic_ref<uint32_t, cuda::thread_scope_device> drained(g_rx_drained[queue]);

	return drained.load(cuda::memory_order_relaxed);
}

/* The queue was empty after all packets read so far were handled. One thread per queue */
static __device__ void rx_queue_drained(int queue)
{
	cuda::atomic_ref<uint32_t, cuda::thread_scope_device> drained(g_rx_drained[queue]);

	drained.store(drained.load(cuda::memory_order_relaxed) + 1, cuda::memory_order_release);
}

/* No repeat from before the response can be left. The first count may be of a look before it */
static __device__ bool note_is_over(const struct in_progress_note *n)
{
	return n->answered && rx_drained(n->queue) - n->drained >= 2;
}

/* False for a repeat of a request whose response the client is still waiting for */
static __device__ bool request_begins(const struct request_id *id, int queue)
{
	struct in_progress_set *set = in_progress_set_of(id);
	struct in_progress_note *room = nullptr;
	bool repeat = false;
	int tries = 0;

	while (!in_progress_lock(set))
		if (++tries == IN_PROGRESS_TRIES)
			return true;
	for (int i = 0; i < IN_PROGRESS_WAYS; i++) {
		struct in_progress_note *n = &set->notes[i];
		if (n->id.client_port == 0 || note_is_over(n))
			room = n;
		else if (same_request(&n->id, id))
			repeat = true;
	}
	if (!repeat && room)
		*room = {*id, (uint16_t)queue, 0, 0};
	in_progress_unlock(set);
	return !repeat;
}

/* The response has been sent. This must not give up: a note left as it is drops every repeat */
static __device__ void request_answered(const struct request_id *id)
{
	struct in_progress_set *set = in_progress_set_of(id);

	while (!in_progress_lock(set))
		;
	for (int i = 0; i < IN_PROGRESS_WAYS; i++) {
		struct in_progress_note *n = &set->notes[i];
		if (n->id.client_port != 0 && !n->answered && same_request(&n->id, id)) {
			n->drained = rx_drained(n->queue);
			n->answered = 1;
		}
	}
	in_progress_unlock(set);
}

#endif /* GAZSI_IN_PROGRESS_CUH */
