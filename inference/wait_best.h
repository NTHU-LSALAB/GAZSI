/*
 * Wait rule "best": has waiting paid lately?
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * The dispatcher holds n requests. A batch of m takes as long per request as one of n
 * if the wait for the other m - n lasts L = T(n) * m / n - T(m), T being the measured
 * time of a batch. A wait for m ends when they are there or after L. If they come after
 * t, it has saved L - t; if they do not, it has cost L. The average of that over the
 * recent batches is the gain of waiting for m with n in hand. The dispatcher waits for m
 * if the gain is above L / 3, and for the m that is furthest above, if there are several.
 * Each request that comes makes it decide again, with the new n. It does not wait if nobody
 * came the last time it held n.
 * An average of few batches is uncertain by about that much: with a limit of 0, half of
 * the waits that just break even would be tried, and those cost response time.
 *
 * Requests that come at random with a mean interval of a have an average gain of
 * P(t < L) * (L - a) for the next one, so a wait needs a well below L. Clients that answer
 * a response with a new request come back together after about the same time, and the
 * gain says so for each n and m. A single late client costs one L in the average; that
 * alone does not stop the waiting.
 *
 * While the dispatcher waits, RX runs and the time is seen. While a batch runs, RX may
 * be off the GPU, and all that is known at the end is how many requests came. Those that
 * did not come during the whole batch would not have come during a wait either. If one
 * did come, waiting might have paid, so RX stays on at the start of the next batch of
 * that size and the requests are timed as if the dispatcher had waited. It also stays on
 * for as long as a wait of this batch was to last.
 */
#ifndef GAZSI_WAIT_BEST_H
#define GAZSI_WAIT_BEST_H

#include <math.h>
#include <string.h>
#include "wait_policy.h"

/*
 * When each request was first seen, by its position in the order of publication.
 * Written by the main loop only. A position is reused after RING_SIZE requests,
 * and no more than that can be outstanding.
 */
struct gazsi_arrivals {
	uint64_t seen_ns[INFERENCE_RING_SIZE];
	uint32_t count;
};

/* Main loop: published is the running count of requests (it wraps). */
static inline void gazsi_arrivals_note(struct gazsi_arrivals *a, uint32_t published, uint64_t now_ns)
{
	uint32_t count = a->count;

	if (count == published)
		return;
	for (; count != published; count++)
		a->seen_ns[count % INFERENCE_RING_SIZE] = now_ns;
	__atomic_store_n(&a->count, published, __ATOMIC_RELEASE);
}

/* Dispatcher: when the request at this position was seen, now_ns if not noted yet. */
static inline uint64_t gazsi_arrival_ns(const struct gazsi_arrivals *a, uint32_t pos, uint64_t now_ns)
{
	uint32_t noted = __atomic_load_n(&a->count, __ATOMIC_ACQUIRE);

	return (int32_t)(noted - pos) > 0 ? a->seen_ns[pos % INFERENCE_RING_SIZE] : now_ns;
}

/*
 * Measured time of a batch by size, smoothed. The first run of a size is often slow
 * and is left out: one outlier could make a size look too dear to ever run again.
 */
struct gazsi_batch_times {
	double us[BATCH_MAX_SIZE + 1];  /* 0 = not measured yet */
	bool ran[BATCH_MAX_SIZE + 1];
};

static inline void gazsi_batch_time_add(struct gazsi_batch_times *t, int n, double us)
{
	if (t->ran[n])
		t->us[n] += t->us[n] > 0.0 ? (us - t->us[n]) / 8.0 : us;
	t->ran[n] = true;
}

/* A size not measured yet is taken to be as fast as the next smaller one, so it gets
 * its chance. 0 = nothing known. */
static inline double gazsi_batch_time_us(const struct gazsi_batch_times *t, int n)
{
	while (n > 1 && t->us[n] == 0.0)
		n--;
	return t->us[n];
}

/* The wait at which m requests take as long as they do in batches of n. With a batch
 * time of c0 + n * cm this is c0 * (m - n) / n. */
static inline double gazsi_best_limit_us(const struct gazsi_batch_times *t, int n, int m)
{
	return fmin(gazsi_batch_time_us(t, n) * m / n - gazsi_batch_time_us(t, m), ADAPTIVE_MAX_WAIT_US);
}

/* No request that comes later than this is worth waiting for. */
static inline double gazsi_best_window_us(const struct gazsi_batch_times *t, int n)
{
	double us = 0.0;

	for (int m = n + 1; m <= BATCH_MAX_SIZE; m++)
		us = fmax(us, gazsi_best_limit_us(t, n, m));
	return us;
}

struct gazsi_next_arrival {
	struct {
		double gain_us;
		bool known;
	} wait[BATCH_MAX_SIZE + 1][BATCH_MAX_SIZE + 1]; /* from holding the first number to the second */
	bool came[BATCH_MAX_SIZE + 1];        /* last time it held that many, another one did come */
	uint64_t held_ns[BATCH_MAX_SIZE + 1]; /* this batch: when it came to hold that many, 0 = never */
	int held;          /* requests held now */
	uint64_t until_ns; /* this batch: the latest time a wait was to last to */
	uint32_t next;     /* position of the request it waits for */
	uint64_t since_ns; /* when it came to hold them */
};

/* Dispatcher: it holds `held` requests from now on, `claimed` were ever claimed. */
static inline void gazsi_next_hold(struct gazsi_next_arrival *e, int held, uint32_t claimed,
				   uint64_t now_ns)
{
	e->held = held;
	e->next = claimed;
	e->since_ns = now_ns;
	e->held_ns[held] = now_ns;
}

/* Dispatcher: a new batch starts with `held` requests. */
static inline void gazsi_next_begin(struct gazsi_next_arrival *e, int held, uint32_t claimed,
				    uint64_t now_ns)
{
	memset(e->held_ns, 0, sizeof(e->held_ns));
	e->until_ns = 0;
	gazsi_next_hold(e, held, claimed, now_ns);
}

/* Request number `total` of this batch was there at at_ns, or was not there yet: one
 * sample for every number of requests the dispatcher held on the way. */
static inline void gazsi_next_add(struct gazsi_next_arrival *e, const struct gazsi_batch_times *t,
				  int total, uint64_t at_ns, bool there)
{
	for (int n = 1; n < total && n <= e->held; n++) {
		double limit_us = gazsi_best_limit_us(t, n, total);

		if (e->held_ns[n] == 0 || limit_us <= 0.0)
			continue;
		double us = at_ns > e->held_ns[n] ? (double)(at_ns - e->held_ns[n]) / 1000.0 : 0.0;
		if (!there && us + 1.0 < limit_us) /* it might still have come in time */
			continue;
		double gain_us = there && us <= limit_us ? limit_us - us : -limit_us;
		double *mean = &e->wait[n][total].gain_us;

		*mean += e->wait[n][total].known ? (gain_us - *mean) / 8.0 : gain_us;
		e->wait[n][total].known = true;
	}
}

/* Dispatcher: the wait paid off, it holds `held` requests now. */
static inline void gazsi_next_came(struct gazsi_next_arrival *e, const struct gazsi_batch_times *t,
				   int held, uint32_t claimed, uint64_t now_ns)
{
	e->came[e->held] = true;
	for (int total = e->held + 1; total <= held; total++)
		gazsi_next_add(e, t, total, now_ns, true);
	gazsi_next_hold(e, held, claimed, now_ns);
}

/*
 * Dispatcher: the batch is done and `came` requests are waiting. RX was on until
 * look_until_ns, so the ones seen by then are timed; the others that came are only
 * known to be later than that. The rest did not come before the end of the batch.
 */
static inline void gazsi_next_batch_done(struct gazsi_next_arrival *e, const struct gazsi_batch_times *t,
					 const struct gazsi_arrivals *a, uint32_t came,
					 uint64_t look_until_ns, uint64_t now_ns)
{
	e->came[e->held] = came > 0;
	for (uint32_t i = 0; e->held + (int)i < BATCH_MAX_SIZE; i++) {
		int total = e->held + (int)i + 1;

		if (i >= came) {
			gazsi_next_add(e, t, total, now_ns, false);
			continue;
		}
		uint64_t seen_ns = gazsi_arrival_ns(a, e->next + i, now_ns);
		bool timed = seen_ns <= look_until_ns;
		gazsi_next_add(e, t, total, timed ? seen_ns : look_until_ns, timed);
	}
}

/* Wait for more until then, 0 = dispatch. */
static inline uint64_t gazsi_best_until_ns(struct gazsi_next_arrival *e, const struct gazsi_batch_times *t)
{
	double best_us = 0.0;
	uint64_t until_ns = 0;

	if (!e->came[e->held]) /* nobody is left to wait for */
		return 0;
	for (int m = e->held + 1; m <= BATCH_MAX_SIZE; m++) {
		double limit_us = gazsi_best_limit_us(t, e->held, m);
		double above_us = e->wait[e->held][m].gain_us - limit_us / 3.0;

		if (limit_us > 0.0 && e->wait[e->held][m].known && above_us > best_us) {
			best_us = above_us;
			until_ns = e->since_ns + (uint64_t)(limit_us * 1000.0);
		}
	}
	if (until_ns > e->until_ns)
		e->until_ns = until_ns;
	return until_ns;
}

/*
 * Dispatcher: the batch starts, RX is to stay on until then, 0 = it may leave. A wait for
 * eight that ended when the fifth came has to learn whether the other three were in time:
 * else its old gain stays, and it is made again for every batch.
 */
static inline uint64_t gazsi_best_look_ns(const struct gazsi_next_arrival *e, const struct gazsi_batch_times *t)
{
	if (e->held == BATCH_MAX_SIZE || !e->came[e->held]) /* no more fit, or nobody is left to come */
		return 0;
	double window_us = gazsi_best_window_us(t, e->held);
	uint64_t look_ns = window_us > 0.0 ? e->since_ns + (uint64_t)(window_us * 1000.0) : 0;

	return look_ns > e->until_ns ? look_ns : e->until_ns;
}

#endif
