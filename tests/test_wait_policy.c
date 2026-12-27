/*
 * CPU only. From code/:
 * cc -std=c11 -O2 -Wall -Wextra -Werror tests/test_wait_policy.c -o test_wait
 * ./test_wait
 */
#include <assert.h>
#include <stdio.h>
#include "../inference/wait_policy.h"

#define US 1000ULL

static struct inference_ring_slot client(int id)
{
	return (struct inference_ring_slot){
		.ip_src_addr = 1, .ip_dst_addr = 2, .tcp_src_port = 10,
		.tcp_dst_port = (uint16_t)(100 + id), .record_count = 1
	};
}

static void add(struct gazsi_peers *p, int id)
{
	struct inference_ring_slot slot = client(id);
	gazsi_add_peer(p, &slot);
}

static void decisions(void)
{
	struct gazsi_wait_history h = {0};
	struct gazsi_peers a = {0}, b = {0}, ab = {0};
	add(&a, 0);
	add(&b, 1);
	add(&ab, 0);
	add(&ab, 1);
	add(&ab, 1);
	assert(ab.count == 2);
	assert(!gazsi_wait_budget_ns(&h, &a, 1, 0, 0));
	gazsi_note_publish(&h, &a, 0, 1000);
	assert(!gazsi_wait_budget_ns(&h, &a, 1, US, 1000));
	assert(!gazsi_wait_budget_ns(&h, &b, 1, US, 0)); /* new connection only */
	gazsi_note_publish(&h, &b, 2000 * US, 1000);
	assert(gazsi_wait_budget_ns(&h, &a, 1, 2010 * US, 0) == 500 * US);
	assert(!gazsi_wait_budget_ns(&h, &a, 1, 4000 * US, 1000)); /* idle */
	gazsi_note_publish(&h, &ab, 5000 * US, 3000);
	assert(!gazsi_wait_budget_ns(&h, &ab, 2, 5010 * US, 1000));
	assert(!gazsi_wait_budget_ns(&h, &a, BATCH_MAX_SIZE, 5010 * US, 1000));
	assert(gazsi_wait_budget_ns(&h, &b, 1, 6999 * US, 10000) == US);
	assert(gazsi_wait_budget_ns(&h, &b, 4, 5100 * US, 1000) == 250 * US);
	/* A departing client can cause one timeout. The next singleton does not wait. */
	gazsi_note_publish(&h, &a, 9000 * US, 1100);
	assert(!gazsi_wait_budget_ns(&h, &a, 1, 9300 * US, 1000));
	/* Every request on a new connection: nobody returns, never wait. */
	struct gazsi_peers c = {0};
	add(&c, 2);
	gazsi_note_publish(&h, &b, 10000 * US, 4000);
	assert(!gazsi_wait_budget_ns(&h, &c, 1, 10000 * US, 1e9));
	assert(gazsi_wait_budget_ns(&h, &a, 1, 10000 * US, 1e9) ==
	       ADAPTIVE_MAX_WAIT_US * US);
	/* Same XOR, distinct TCP tuples. */
	struct inference_ring_slot s = client(0);
	s.ip_src_addr ^= 1;
	s.ip_dst_addr ^= 1;
	gazsi_add_peer(&a, &s);
	assert(a.count == 2);
}

static void queue(void)
{
	static struct inference_ring_buffer r;
	struct index_queue *q = &r.request_queue;
	for (int i = 0; i < IQ_CAPACITY; i++)
		q->entries[i] = IQ_EMPTY;
	assert(gazsi_wait_claim(&r, 4) == -1);
	q->tail = 1; /* reserved, producer has not stored the entry yet */
	assert(gazsi_wait_claim(&r, 4) == -1 && q->head == 0);
	q->entries[0] = 1;
	assert(gazsi_wait_claim(&r, 4) == -1 && q->head == 1); /* stale */
	cpu_iq_push(q, INFERENCE_RING_SIZE);
	assert(gazsi_wait_claim(&r, 4) == -1);
	r.slots[2].ready = UVM_STATUS_PARAM_READY;
	r.slots[2].record_count = 3;
	cpu_iq_push(q, 2);
	assert(gazsi_wait_claim(&r, 2) == GAZSI_WAIT_NO_ROOM);
	assert(r.slots[2].ready == UVM_STATUS_PARAM_READY && q->head == 2);
	assert(gazsi_wait_claim(&r, 3) == 2);
	assert(r.slots[2].ready == UVM_STATUS_PROCESSING && q->head == q->tail);
	assert(gazsi_wait_claim(&r, 3) == -1);
}

struct result {
	int batches, requests, waits, hits, expired;
	uint64_t total_wait;
};

static int earliest(const uint64_t *ready, int clients)
{
	int first = 0;
	for (int i = 1; i < clients; i++)
		if (ready[i] < ready[first])
			first = i;
	return first;
}

/* Closed loop. Each client can return only after its own batch completes.
 * Two initial waves, then independent jitter. late_rx postpones publication
 * of NIC backlog until AFTER the response snapshot (zero in-batch signal).
 * The affine fixture is exact: recover its intercept from two distinct sizes.
 * No client count, simulator clock forecast or return delay enters the policy. */
static struct result simulate(int clients, bool adaptive, bool late_rx, bool drop_peers)
{
	uint64_t ready[32], now = 0;
	const uint64_t end = 3000000 * US;
	struct gazsi_wait_history h = {0};
	struct result s = {0};
	double c0 = 0;
	int first_n = 0;
	long first_us = 0;
	assert(clients > 0 && clients <= 32);
	for (int i = 0; i < clients; i++)
		ready[i] = i < (clients + 1) / 2 ? 0 : 100 * US;
	while (now < end) {
		int batch[BATCH_MAX_SIZE], n = 0;
		struct gazsi_peers peers = {0};
		int next = earliest(ready, clients);
		if (now < ready[next])
			now = ready[next];
		do {
			batch[n++] = next;
			add(&peers, next);
			ready[next] = UINT64_MAX;
			next = earliest(ready, clients);
		} while (n < BATCH_MAX_SIZE && ready[next] <= now);
		uint64_t start = now;
		uint64_t budget = adaptive ? gazsi_wait_budget_ns(&h, &peers, n, now, c0) : 0;
		if (budget) {
			int initial = n;
			s.waits++;
			while (n < BATCH_MAX_SIZE && gazsi_missing_peers(&h.last, &peers)) {
				if (ready[next] >= start + budget) {
					now = start + budget;
					s.expired++;
					break;
				}
				now = ready[next];
				batch[n++] = next;
				add(&peers, next);
				ready[next] = UINT64_MAX;
				next = earliest(ready, clients);
			}
			s.hits += n > initial;
			s.total_wait += now - start;
		}
		assert(now - start <= budget && budget <= ADAPTIVE_MAX_WAIT_US * US);
		long elapsed = 2000 + 480 * n;
		now += elapsed * US;
		if (now > end)
			break;
		if (!first_n) {
			first_n = n;
			first_us = elapsed;
		} else if (first_n != n) {
			c0 = first_us - (double)(elapsed - first_us) * first_n / (n - first_n);
		}
		if (late_rx)
			for (int i = 0; i < clients; i++)
				if (ready[i] <= now)
					ready[i] = now + 25 * US;
		gazsi_note_publish(&h, &peers, now, elapsed);
		for (int i = 0; i < n; i++) {
			int id = batch[i];
			if (drop_peers && s.batches >= 3 && id != 0)
				continue; /* no more requests from this peer */
			ready[id] = now + (270 + (id * 17 + s.batches * 13) % 61) * US;
		}
		s.requests += n;
		s.batches++;
	}
	return s;
}

int main(void)
{
	decisions();
	queue();
	/* Once all but one peer leave, expire exactly once and stop waiting. */
	struct result drop = simulate(4, true, false, true);
	assert(drop.expired == 1 && drop.waits == drop.hits + 1);
	assert(drop.batches > 1000 && drop.waits < 5);
	int loads[] = {1, 2, 3, 4, 5, 8, 16};
	for (int late = 0; late <= 1; late++) {
		for (unsigned i = 0; i < sizeof(loads) / sizeof(loads[0]); i++) {
			int c = loads[i];
			struct result a = simulate(c, false, late, false);
			struct result b = simulate(c, true, late, false);
			double greedy = (double)a.requests / a.batches;
			double adaptive = (double)b.requests / b.batches;
			printf("late=%d C=%2d mean=%.3f->%.3f completed=%d->%d waits=%d hits=%d\n",
			       late, c, greedy, adaptive, a.requests, b.requests, b.waits, b.hits);
			if (c == 1) {
				assert(b.waits == 0 && b.total_wait == 0);
				assert(b.requests == a.requests);
			} else if (c <= BATCH_MAX_SIZE) {
				assert(adaptive > greedy * 1.5 && b.requests > a.requests);
			}
		}
	}
	puts("PASS");
	return 0;
}
