/*
 * Wait rule "best" on a virtual clock. CPU only. From code/:
 * cc -std=c11 -O2 -Wall -Wextra -Werror tests/test_wait_best.c -o test_best -lm
 * ./test_best
 * Rule "conn" is covered by test_wait_policy.c.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../inference/wait_best.h"

#define LEAD_US 300 /* RX is back this long before a batch is expected to end */

static int checks, failures;
#define CHECK(cond, ...) do { \
	checks++; \
	if (!(cond)) { failures++; printf("  FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

/* Clients send, RX publishes in order of arrival while it is on, the dispatcher
 * claims in that order. Times in us. */
struct loop {
	bool wait;
	double turnaround, think;       /* response to next request; mean extra pause */
	double late;                    /* share of the requests that come 1.5 to 5.5 ms late */
	double slow_first;              /* the first batch of each size takes this much longer */
	double due[64];                 /* when the clients send */
	int ndue;
	uint32_t published, claimed;
	double now, off_from, off_to;
	struct gazsi_arrivals arrivals;
	struct gazsi_next_arrival next;
	struct gazsi_batch_times times;
	double last_us[BATCH_MAX_SIZE + 1];
	long batches, requests, waits, empty, looks;
};
static struct loop l;

static uint64_t ns(double us) { return (uint64_t)(us * 1000.0) + 1000000000ULL; }

static void advance(double to)
{
	for (;;) {
		int first = -1;
		for (int i = 0; i < l.ndue; i++)
			if (first < 0 || l.due[i] < l.due[first])
				first = i;
		if (first < 0)
			break;
		double at = l.due[first], seen = at >= l.off_from && at < l.off_to ? l.off_to : at;
		if (seen > to)
			break;
		l.due[first] = l.due[--l.ndue];
		gazsi_arrivals_note(&l.arrivals, ++l.published, ns(seen + 10));
	}
	l.now = to;
}

static int claim(int room)
{
	int n = (int)(l.published - l.claimed);

	n = n > room ? room : n;
	l.claimed += (uint32_t)n;
	return n;
}

/* The dispatcher of main.c. */
static void one_batch(void)
{
	int n, more = 1;
	uint64_t until, look_ns = 0;

	while ((n = claim(BATCH_MAX_SIZE)) == 0)
		advance(l.now + 5);
	gazsi_next_begin(&l.next, n, l.claimed, ns(l.now));
	while (l.wait && more > 0 && (until = gazsi_best_until_ns(&l.next, &l.times)) != 0) {
		CHECK(until <= l.next.since_ns + ADAPTIVE_MAX_WAIT_US * 1000ULL, "a wait beyond the limit");
		while ((more = claim(BATCH_MAX_SIZE - n)) == 0 && ns(l.now) < until)
			advance(l.now + 2);
		l.waits += more > 0;
		l.empty += more == 0;
		if (more > 0) {
			n += more;
			gazsi_next_came(&l.next, &l.times, n, l.claimed, ns(l.now));
		}
	}
	if (l.wait)
		look_ns = gazsi_best_look_ns(&l.next, &l.times);
	l.looks += look_ns != 0;
	l.off_from = look_ns ? fmax(l.now, (double)(look_ns - 1000000000ULL) / 1000) : l.now;
	l.off_to = l.now + l.last_us[n] - LEAD_US;
	double us = (2000 + 480 * n + rand() % 40) * (l.last_us[n] > 0 ? 1.0 : l.slow_first);
	advance(l.now + us);
	l.off_from = l.off_to = 0;
	if (l.wait)
		gazsi_next_batch_done(&l.next, &l.times, &l.arrivals, l.published - l.claimed,
				      l.last_us[n] <= LEAD_US ? UINT64_MAX : look_ns, ns(l.now));
	gazsi_batch_time_add(&l.times, n, us);
	l.last_us[n] = us;
	for (int i = 0; i < n; i++)
		l.due[l.ndue++] = l.now + l.turnaround + 32 * i + rand() % 40 +
			(rand() / (RAND_MAX + 1.0) < l.late ? 1500 + rand() % 4000 : 0) -
			(l.think > 0 ? l.think * log(1.0 - rand() / (RAND_MAX + 1.0)) : 0);
	l.batches++;
	l.requests += n;
}

static void start(bool wait, int clients, double think, double slow_first, double late)
{
	memset(&l, 0, sizeof(l));
	l.wait = wait;
	l.turnaround = 217;
	l.think = think;
	l.slow_first = slow_first;
	l.late = late;
	l.published = l.claimed = l.arrivals.count = UINT32_MAX - 500; /* the counts wrap */
	srand(1);
	for (int i = 0; i < clients; i++)
		l.due[l.ndue++] = 300.0 * i;
	while (l.batches < 200)
		one_batch();
	l.batches = l.requests = l.waits = l.empty = l.looks = 0;
}

static double run(bool wait, int clients, double think, double slow_first, double late)
{
	start(wait, clients, think, slow_first, late);
	double from = l.now;
	while (l.now - from < 20e6)
		one_batch();
	return l.requests / (l.now - from) * 1e6;
}

/* Clients that leave are waited for once or twice, not for ever. */
static void test_leaving(void)
{
	for (int before = 3; before <= BATCH_MAX_SIZE; before++)
		for (int after = 1; after < before; after++) {
			start(true, before, 0, 1, 0);
			for (int i = 0; i < 50; i++)
				one_batch();
			while (l.ndue < before) /* until all of them are about to send */
				advance(l.now + 1), l.ndue < before && l.published != l.claimed ? one_batch() : (void)0;
			l.ndue = after;
			l.empty = 0;
			for (int i = 0; i < 200; i++)
				one_batch();
			CHECK(l.empty <= 3, "%d clients, then %d: %ld empty waits", before, after, l.empty);
		}
}

static void test_times(void)
{
	/* Five barely faster than one by one, eight in 5850 us. */
	struct gazsi_batch_times t = {.us = {[1] = 2435, [4] = 3480, [5] = 4380, [6] = 4833, [7] = 5621, [8] = 5850}};
	struct gazsi_next_arrival e = {.held = 4, .since_ns = 1000000};

	CHECK(gazsi_best_limit_us(&t, 4, 5) < 0, "one more is a loss");
	CHECK(fabs(gazsi_best_limit_us(&t, 4, 8) - 1110) < 1e-6, "four more are not");
	CHECK(gazsi_best_window_us(&t, 4) == 1110 && gazsi_best_window_us(&t, BATCH_MAX_SIZE) == 0, "window");
	CHECK(gazsi_best_limit_us(&t, 1, 8) == ADAPTIVE_MAX_WAIT_US, "limit not capped");
	CHECK(gazsi_batch_time_us(&t, 3) == 2435 && gazsi_batch_time_us(&t, 4) == 3480, "size not measured yet");

	/* Holding 4: the other four come after 200 us. That saves 910 us of the 1110. */
	e.held_ns[4] = e.since_ns;
	CHECK(gazsi_best_until_ns(&e, &t) == 0, "waited without having seen anyone come");
	struct gazsi_arrivals a = {.seen_ns = {1100000, 1150000, 1180000, 1200000}, .count = 4};
	gazsi_next_batch_done(&e, &t, &a, 4, 3000000, 6000000);
	CHECK(e.wait[4][8].known && fabs(e.wait[4][8].gain_us - 910) < 1e-6, "gain %f", e.wait[4][8].gain_us);
	CHECK(!e.wait[4][5].known, "one more is never worth a wait");
	CHECK(gazsi_best_until_ns(&e, &t) == 1000000 + 1110000, "until the limit for eight");
	/* Too late once: still worth it. Late again and again: no more. Nobody: at once no more. */
	a.seen_ns[1] = a.seen_ns[2] = a.seen_ns[3] = 1000000 + 1111000;
	int late = 0;
	while (gazsi_best_until_ns(&e, &t) != 0 && late < 100) {
		gazsi_next_batch_done(&e, &t, &a, 4, 3000000, 6000000);
		late++;
	}
	CHECK(late > 1 && late < 6, "%d late ones before the waiting stopped", late);
	e.wait[4][8].gain_us = 910;
	gazsi_next_batch_done(&e, &t, &a, 0, 0, 6000000);
	CHECK(gazsi_best_until_ns(&e, &t) == 0, "nothing came last time");
	/* RX was off: a request that came during the batch says nothing about the time. */
	double before = e.wait[4][8].gain_us;
	gazsi_next_batch_done(&e, &t, &a, 4, 0, 6000000);
	CHECK(e.wait[4][8].gain_us == before && e.came[4], "learned a time nobody saw");
	/* Three came and RX was off: the eighth was not there in the whole batch. */
	gazsi_next_batch_done(&e, &t, &a, 3, 0, 6000000);
	CHECK(e.wait[4][8].gain_us < before, "the eighth was missing");
	/* A gain of just a third of the limit is within the noise. */
	e.wait[4][6].gain_us = e.wait[4][7].gain_us = 0;
	e.wait[4][8].gain_us = 369;
	CHECK(gazsi_best_until_ns(&e, &t) == 0, "369 of 1110 us");
	e.wait[4][8].gain_us = 371;
	CHECK(gazsi_best_until_ns(&e, &t) != 0, "371 of 1110 us");

	/* The first run of a size does not count, later ones are smoothed. */
	t = (struct gazsi_batch_times){0};
	CHECK(gazsi_best_window_us(&t, 1) == 0, "waited without knowing any batch time");
	gazsi_batch_time_add(&t, 2, 90000);
	CHECK(t.us[2] == 0, "first run counted");
	gazsi_batch_time_add(&t, 2, 2800);
	gazsi_batch_time_add(&t, 2, 3600);
	CHECK(t.us[2] == 2900, "not smoothed");
}

/* Eight used to come together. Now the fifth comes after 1000 us and the others while the
 * model runs: five gain nothing, so the wait has to end. */
static void test_partly_late(void)
{
	struct gazsi_batch_times t = {.us = {[1] = 2435, [4] = 3480, [5] = 3600, [6] = 4400, [7] = 5100, [8] = 5850}};
	struct gazsi_next_arrival e = {.came = {[4] = true}};
	int waits = 0;

	e.wait[4][8].gain_us = 900; e.wait[4][8].known = true;
	for (uint64_t start = 1000000, end; waits < 100; start = end + 1000000) {
		struct gazsi_arrivals a = {.count = 4};
		uint64_t until, look, now = start;

		gazsi_next_begin(&e, 4, 0, now);
		until = gazsi_best_until_ns(&e, &t);
		if (until < start + 1000000)
			break;
		waits++;
		now = start + 1000000;
		gazsi_next_came(&e, &t, 5, 1, now);
		CHECK(gazsi_best_until_ns(&e, &t) == 0, "holding five, there is nothing to wait for");
		look = gazsi_best_look_ns(&e, &t);
		CHECK(waits == 1 || look == until, "RX leaves %.0f us before the end of the wait", ((double)until - (double)look) / 1000);
		for (int i = 1; i < 4; i++)
			a.seen_ns[i] = now + 2000000;
		end = now + 3600000;
		gazsi_next_batch_done(&e, &t, &a, 3, look, end);
	}
	CHECK(waits > 0 && waits < 6, "%d waits before it stopped", waits);

	/* Nobody else comes, or no more fit: RX has nothing to look for */
	gazsi_next_begin(&e, 4, 0, 1000000);
	e.came[4] = false;
	CHECK(gazsi_best_look_ns(&e, &t) == 0, "looks although nobody came");
	gazsi_next_came(&e, &t, 8, 4, 1100000);
	e.came[8] = true;
	CHECK(gazsi_best_look_ns(&e, &t) == 0, "looks with a full batch");
}

int main(void)
{
	double none, best;

	test_times();
	test_leaving();
	test_partly_late();
	for (int c = 1; c <= 32; c++) {
		/* First runs that take four times as long must not matter for long. */
		for (double slow = 1; slow <= 4; slow += 3) {
			none = run(false, c, 0, slow, 0);
			best = run(true, c, 0, slow, 0);
			CHECK(c > 1 || l.waits + l.empty + l.looks == 0, "one client waited");
			CHECK(best > (c > 1 && c <= BATCH_MAX_SIZE ? 1.2 : 0.95) * none,
			      "%d clients, first run x%.0f: %.0f req/s, %.0f without waiting", c, slow, best, none);
			CHECK(c > BATCH_MAX_SIZE || l.requests > (c - 0.02) * l.batches,
			      "%d clients: %.2f per batch", c, (double)l.requests / l.batches);
		}
		/* One late client must not end the waiting for the others. */
		run(true, c, 0, 1, 0.002);
		CHECK(c > BATCH_MAX_SIZE || l.requests > (c - 0.08) * l.batches,
		      "%d clients, some late: %.2f per batch", c, (double)l.requests / l.batches);
		/* Users who think: something to gain if it is short, little to lose if not. */
		for (double think = 200; think < 20000; think *= 2.5) {
			none = run(false, c, think, 1, 0);
			best = run(true, c, think, 1, 0);
			CHECK(best > 0.98 * none, "%d thinking %.0f us: %.0f req/s, %.0f without waiting", c, think, best, none);
		}
	}
	printf("%d checks, %d failures\n", checks, failures);
	return failures != 0;
}
