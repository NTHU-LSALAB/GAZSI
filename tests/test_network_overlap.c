/*
 * How much of a model run the RX and TX slices cover, with made-up GPU events, and
 * how many packets waited when RX came back, with made-up traffic.
 * CPU only: needs the CUDA headers, but no GPU and no CUDA library.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#include <stdbool.h>
#include "../inference/stage_trace.h"

struct CUevent_st {
	double us;
	int done;
};

static double now_us;
static int checks, failures;

/* What stage_trace.h calls, on a clock set by the test */
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t stream)
{
	(void)stream;
	*e = (struct CUevent_st){now_us, 1};
	return cudaSuccess;
}

cudaError_t cudaEventQuery(cudaEvent_t e)
{
	return e->done ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b)
{
	*ms = (float)((b->us - a->us) / 1000.0);
	return a->done && b->done ? cudaSuccess : cudaErrorNotReady;
}

#define CHECK(cond, ...) do { \
	checks++; \
	if (!(cond)) { \
		failures++; \
		printf("FAIL line %d: ", __LINE__); \
		printf(__VA_ARGS__); \
		printf("\n"); \
	} \
} while (0)

static int near(double a, double b)
{
	return fabs(a - b) < 0.02;
}

static struct gazsi_stage_trace *new_trace(void)
{
	static struct CUevent_st events[4 * GAZSI_STAGE_SLICES], batch_begin;
	static struct gazsi_stage_record record;
	static struct gazsi_stage_trace t;

	memset(&t, 0, sizeof(t));
	memset(events, 0, sizeof(events));
	for (int i = 0; i < 2 * GAZSI_STAGE_SLICES; i++) {
		t.slices[i % 2].begin[i / 2] = &events[2 * i];
		t.slices[i % 2].end[i / 2] = &events[2 * i + 1];
	}
	batch_begin = (struct CUevent_st){0.0, 1};
	t.batch_ev[GAZSI_GPU_BEGIN] = &batch_begin;
	t.records = &record;
	return &t;
}

static void slice(struct gazsi_stage_trace *t, int tx, double from, double to)
{
	now_us = from;
	gazsi_stage_slice_begin(t, tx, NULL);
	now_us = to;
	gazsi_stage_slice_end(t, tx, NULL);
}

/* The model runs from 1000 to 2000 us after the batch began. */
static struct gazsi_stage_record *measure(struct gazsi_stage_trace *t)
{
	t->records->gpu_us[GAZSI_GPU_MODEL_BEGIN] = 1000.0;
	t->records->gpu_us[GAZSI_GPU_MODEL_END] = 2000.0;
	gazsi_stage_overlap(t, t->records);
	return t->records;
}

static void begin(struct gazsi_stage_trace *t)
{
	static struct inference_ring_buffer ring;
	struct gazsi_batch_item item = {0};

	gazsi_stage_begin(t, 0, &ring, &item, 1);
}

static void test_cases(void)
{
	struct gazsi_stage_trace *t = new_trace();
	struct gazsi_stage_record *r;

	begin(t);
	r = measure(t);
	CHECK(isnan(r->net_share), "no slices must leave the columns empty, got %f", r->net_share);

	/* Network off during the model: before and after do not count */
	t = new_trace();
	slice(t, 0, 0, 200);
	begin(t);
	slice(t, 0, 300, 1000);
	slice(t, 1, 2000, 2100);
	r = measure(t);
	CHECK(r->net_share == 0.0 && r->net_slices[0] + r->net_slices[1] == 0, "off: share %f slices %u+%u",
	      r->net_share, r->net_slices[0], r->net_slices[1]);

	/* Back only for the last 300 us */
	t = new_trace();
	slice(t, 0, 0, 200);
	begin(t);
	slice(t, 0, 1700, 1900);
	slice(t, 0, 1900, 2100);
	r = measure(t);
	CHECK(near(r->net_us[0], 300) && near(r->net_us[1], 0) && near(r->net_share, 0.3) &&
	      r->net_slices[0] == 2 && r->net_slices[1] == 0,
	      "end only: rx %f tx %f share %f slices %u+%u", r->net_us[0], r->net_us[1], r->net_share,
	      r->net_slices[0], r->net_slices[1]);

	/* RX and TX at the same time are counted once in the share */
	t = new_trace();
	begin(t);
	slice(t, 0, 1000, 1600);
	slice(t, 1, 1400, 1800);
	r = measure(t);
	CHECK(near(r->net_us[0], 600) && near(r->net_us[1], 400) && near(r->net_share, 0.8),
	      "both: rx %f tx %f share %f", r->net_us[0], r->net_us[1], r->net_share);

	/* A slice that was already running when the batch began, and one that still runs */
	t = new_trace();
	slice(t, 0, -500, 1250);
	begin(t);
	slice(t, 0, 1500, 9999);
	t->slices[0].end[1]->done = 0;
	r = measure(t);
	CHECK(near(r->net_us[0], 750) && near(r->net_share, 0.75), "edges: rx %f share %f", r->net_us[0], r->net_share);

	/* More slices than are kept: unknown, not a wrong number */
	t = new_trace();
	begin(t);
	for (int i = 0; i <= GAZSI_STAGE_SLICES; i++)
		slice(t, 1, 1000 + i * 0.5, 1000.4 + i * 0.5);
	r = measure(t);
	CHECK(isnan(r->net_share), "too many slices must leave the columns empty, got %f", r->net_share);
}

/* Random slices against a count of every microsecond */
static void test_random(void)
{
	for (int round = 0; round < 20000; round++) {
		struct gazsi_stage_trace *t = new_trace();
		static char on[2][3000];
		int us[2] = {0, 0}, either = 0;

		memset(on, 0, sizeof(on));
		for (int tx = 0; tx < 2; tx++) {
			/* Earlier batches, so that the kept slices wrap around */
			t->slices[tx].launched = (uint32_t)(rand() % 5000);
			for (int at = rand() % 900, first = 1; at < 2900; first = 0) {
				int len = 1 + rand() % 400, end = at + len < 3000 ? at + len : 3000;
				slice(t, tx, at, end);
				if (first)
					t->slices_from[tx] = t->slices[tx].launched - 1;
				memset(&on[tx][at], 1, (size_t)(end - at));
				at = end + rand() % 300;
			}
		}
		for (int i = 1000; i < 2000; i++) {
			us[0] += on[0][i];
			us[1] += on[1][i];
			either += on[0][i] | on[1][i];
		}
		struct gazsi_stage_record *r = measure(t);
		CHECK(near(r->net_us[0], us[0]) && near(r->net_us[1], us[1]) && near(r->net_share * 1000, either),
		      "round %d: %f/%d %f/%d %f/%d", round, r->net_us[0], us[0], r->net_us[1], us[1],
		      r->net_share * 1000, either);
	}
}

/* RX slices of two receives each, as the RX kernel does them, against known queues */
static void test_backlog(void)
{
	static struct gazsi_rx_backlog host[GAZSI_STAGE_MAX_RXQ];
	static struct gazsi_stage_record records[4];
	static struct gazsi_stage_trace t;
	const uint32_t most = 64; /* per receive */

	for (uint32_t waiting = 0; waiting < 700; waiting++)
		for (int between = 0; between < 2; between++) { /* resumed during batch 1, or right after it */
			uint32_t queue[GAZSI_STAGE_MAX_RXQ] = {waiting, waiting / 2, 0, 64};

			memset(&t, 0, sizeof(t));
			memset(records, 0, sizeof(records));
			memset(host, 0, sizeof(host));
			t.records = records;
			t.rx_backlog = host;
			t.count = 1 + between;
			t.cur = between ? NULL : &records[1];
			for (int slice = 0; slice < 12; slice++) {
				if (slice == 0 || slice == 11)
					gazsi_stage_rx_paused(&t);
				if (slice == 11) { /* the next pause, in batch 3 */
					t.count = 3;
					t.cur = &records[3];
				}
				gazsi_stage_rx_slice(&t);
				for (int q = 0; q < GAZSI_STAGE_MAX_RXQ; q++) {
					struct gazsi_rx_backlog state = host[q];

					for (int receive = 0; receive < 2; receive++) {
						uint32_t burst = queue[q] < most ? queue[q] : most;

						queue[q] -= burst;
						gazsi_rx_backlog_add(&state, &host[q], burst, most);
					}
					queue[q] += slice > 7 ? 5 : 0; /* later arrivals do not count */
				}
			}
			const struct gazsi_rx_backlog *l = records[1].rx_backlog;
			CHECK(l[0].packets == waiting && l[1].packets == waiting / 2 && l[2].packets == 0 && l[3].packets == 64,
			      "%u waiting: %u %u %u %u", waiting, l[0].packets, l[1].packets, l[2].packets, l[3].packets);
			CHECK(l[0].complete && l[1].complete && l[2].complete && l[3].complete, "%u waiting: not complete", waiting);
			CHECK(records[0].rx_backlog[0].receives == 0 && records[2].rx_backlog[0].receives == 0, "counted for another batch");
			gazsi_stage_take_backlog(&t);
			CHECK(records[3].rx_backlog[0].packets == 5 && records[3].rx_backlog[0].complete, "next pause: %u",
			      records[3].rx_backlog[0].packets);
		}
}

int main(void)
{
	test_cases();
	test_random();
	test_backlog();
	printf("%d checks, %d failures\n", checks, failures);
	return failures != 0;
}
