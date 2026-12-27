/*
 * Bounded dispatch for sequential, persistent connections.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#ifndef GAZSI_WAIT_POLICY_H
#define GAZSI_WAIT_POLICY_H

#include <stdbool.h>
#include <stdint.h>
#include "gpu_pipeline.h"
#include "slot_claim.h"

#define BATCH_MAX_SIZE 8
#define ADAPTIVE_MAX_WAIT_US 2000

/* Snapshot the routing metadata while we own the slots. Never retain a slot
 * pointer after publication, or use the connection table's lossy hash. */
struct gazsi_peer {
	uint32_t src, dst;
	uint16_t sport, dport;
};

struct gazsi_peers {
	int count;
	struct gazsi_peer peer[BATCH_MAX_SIZE];
};

struct gazsi_wait_history {
	struct gazsi_peers last, older;
	uint64_t published_ns;
	long elapsed_us;
};

static inline bool gazsi_contains_peer(const struct gazsi_peers *set, struct gazsi_peer p)
{
	for (int i = 0; i < set->count; i++) {
		const struct gazsi_peer *q = &set->peer[i];
		if (p.src == q->src && p.dst == q->dst &&
		    p.sport == q->sport && p.dport == q->dport)
			return true;
	}
	return false;
}

static inline void gazsi_add_peer(struct gazsi_peers *set, const struct inference_ring_slot *s)
{
	struct gazsi_peer p = {s->ip_src_addr, s->ip_dst_addr, s->tcp_src_port, s->tcp_dst_port};
	if (set->count < BATCH_MAX_SIZE && !gazsi_contains_peer(set, p))
		set->peer[set->count++] = p;
}

static inline int gazsi_missing_peers(const struct gazsi_peers *last,
                                      const struct gazsi_peers *current)
{
	int missing = 0;
	for (int i = 0; i < last->count; i++)
		if (!gazsi_contains_peer(current, last->peer[i]))
			missing++;
	return missing;
}

static inline void gazsi_note_publish(struct gazsi_wait_history *h,
                                       const struct gazsi_peers *batch,
                                       uint64_t now_ns, long elapsed_us)
{
	h->older = h->last;
	h->last = *batch;
	h->published_ns = now_ns;
	h->elapsed_us = elapsed_us;
}

/* One budget for the whole decision. For m extra records, the affine
 * throughput break-even is w = c0*m/n. Also cap at one saved launch and
 * expire the prediction relative to publication, even after an idle gap. */
static inline uint64_t gazsi_wait_budget_ns(const struct gazsi_wait_history *h,
                                            const struct gazsi_peers *current,
                                            int n, uint64_t now_ns, double c0_us)
{
	const uint64_t cap = ADAPTIVE_MAX_WAIT_US * 1000ULL;
	uint64_t age = now_ns - h->published_ns;
	if (n <= 0 || n >= BATCH_MAX_SIZE || h->elapsed_us <= 0 || age >= cap)
		return 0;

	int m = gazsi_missing_peers(&h->last, current);
	if (!m)
		return 0;

	/* Require overlap or a returning peer, so clients that open a new
	 * connection for every request are never waited for. */
	if (m == h->last.count &&
	    gazsi_missing_peers(&h->older, current) == h->older.count)
		return 0;

	if (m > BATCH_MAX_SIZE - n)
		m = BATCH_MAX_SIZE - n;
	/* One observed size cannot identify the intercept. Probe with at
	 * most half the last service time until the regression has a fit. */
	double cost_us = c0_us > 0.0 ? c0_us : 0.5 * h->elapsed_us;
	double budget_ns = cost_us * 1000.0;
	if (m < n)
		budget_ns *= (double)m / n;
	return budget_ns < cap - age ? (uint64_t)budget_ns : cap - age;
}

/* Only the dispatcher consumes request_queue. Check the head entry before
 * calling the normal claim helper: tail advances before publication, and a
 * blocking pop of a reserved entry would defeat the deadline. A valid READY
 * head cannot change owners under us. Leave an oversized packed slot queued. */
enum { GAZSI_WAIT_NO_ROOM = -2 };

static inline int gazsi_wait_claim(struct inference_ring_buffer *ring, int room)
{
	struct index_queue *q = &ring->request_queue;
	uint32_t head = __atomic_load_n(&q->head, __ATOMIC_RELAXED);
	if (head == __atomic_load_n(&q->tail, __ATOMIC_ACQUIRE))
		return -1;
	int idx = __atomic_load_n(&q->entries[head & IQ_MASK], __ATOMIC_ACQUIRE);
	if (idx == IQ_EMPTY)
		return -1;
	if (idx < 0 || idx >= INFERENCE_RING_SIZE ||
	    __atomic_load_n(&ring->slots[idx].ready, __ATOMIC_ACQUIRE) != UVM_STATUS_PARAM_READY) {
		(void)cpu_iq_pop(q);
		return -1;
	}
	uint32_t records = ring->slots[idx].record_count;
	if (records > (uint32_t)room && records <= MAX_RECORDS_PER_SLOT) /* more is damage: take it, to refuse it */
		return GAZSI_WAIT_NO_ROOM;
	return gazsi_claim_request_slot(ring);
}

#endif
