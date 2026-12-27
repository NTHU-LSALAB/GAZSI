/*
 * GPU Packet Processing - Per-batch stage trace
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Explanatory runs only. Every entry point takes the trace pointer, which is
 * NULL unless GAZSI_STAGE_TRACE is set, and returns immediately in that case.
 * Records go to memory that is allocated and touched before serving starts;
 * the file is written once, after the reader thread has stopped.
 *
 * TWO CLOCKS
 * ==========
 *   CPU points: CLOCK_MONOTONIC, absolute nanoseconds.
 *   GPU points: cudaEvent timestamps, microseconds relative to GAZSI_GPU_BEGIN
 *               of the same batch.
 *
 * CUDA offers no exact conversion between the two, so none is claimed. Instead
 * each record carries the interval [origin_lo_ns, origin_hi_ns] that must
 * contain the CPU time of GAZSI_GPU_BEGIN, derived from causality alone:
 *   - an event cannot complete before the host asked for it to be recorded
 *   - a stream sync cannot return before the events ahead of it completed
 * A GPU point p therefore happened at CPU time origin + p, with the width of
 * the interval as its alignment error. Differences between two GPU points, or
 * between two CPU points, do not carry that error.
 *
 * RX BACKLOG
 * ==========
 * DOCA exposes no queue depth, so what is recorded is an ESTIMATE OF THE
 * BACKLOG AT RESUME, never the depth during the pause: the packets each queue
 * hands over from its relaunch until its first burst below the burst limit.
 * With sliced network I/O a pause is any time RX is kept off for a batch, and
 * the count may go on over several slices. Nothing takes packets during a pause,
 * so the backlog at resume is also the highest of that pause.
 * See struct gazsi_rx_backlog for what it can miss or overcount.
 *
 * NETWORK DURING THE MODEL
 * ========================
 * With sliced network I/O every RX and TX slice sits between two events on its own
 * stream. net_rx_us and net_tx_us are the parts of [gpu_model_begin, gpu_model_end]
 * covered by RX and by TX slices, net_rx_slices and net_tx_slices count those slices,
 * and net_share is the share covered by either. A slice counts from when its stream
 * gets to it. If it then waits for room on the GPU it looks too long: an RX slice
 * without packets polls for 200 us, so check net_rx_us / net_rx_slices against that.
 */

#ifndef GAZSI_STAGE_TRACE_H
#define GAZSI_STAGE_TRACE_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#include "ring_buffer.h"
#include "gpu_pipeline.h"

#define GAZSI_STAGE_MAX_ITEMS 8
#define GAZSI_STAGE_MAX_RXQ   4      /* MAX_QUEUES in doca/defines.h */
#define GAZSI_STAGE_CAPACITY  262144 /* about 10 minutes at 450 batches/s */
#define GAZSI_STAGE_SLICES    1024   /* per stream, far more than one batch can span */

enum gazsi_cpu_point {
	GAZSI_CPU_CLAIM = 0,    /* before the collect call that claimed the first slot */
	GAZSI_CPU_CLOSED,       /* batch membership final, policy wait over */
	GAZSI_CPU_SUBMIT,       /* before GAZSI_GPU_BEGIN is recorded */
	GAZSI_CPU_MODEL_CALL,   /* before the TensorRT / CUDA graph launch call */
	GAZSI_CPU_MODEL_RETURN, /* that call returned */
	GAZSI_CPU_MODEL_SYNC,   /* stream sync after the model returned */
	GAZSI_CPU_FORMAT_SYNC,  /* stream sync after the formatter returned */
	GAZSI_CPU_PUBLISH,      /* before the first slot is handed to TX */
	GAZSI_CPU_PUBLISHED,    /* every slot of the batch handed to TX */
	GAZSI_CPU_NET_SYNC,     /* host observed that RX and TX kernels exited */
	GAZSI_CPU_RESUME_CALL,  /* before RX and TX are relaunched */
	GAZSI_CPU_RESUME_RETURN,/* both relaunch calls returned */
	GAZSI_CPU_POINTS
};

enum gazsi_gpu_point {
	GAZSI_GPU_BEGIN = 0,    /* origin: just ahead of the tokenizer */
	GAZSI_GPU_INPUT_READY,  /* tokenizer finished */
	GAZSI_GPU_MODEL_BEGIN,  /* stream reached the model (after input staging) */
	GAZSI_GPU_MODEL_END,    /* model finished */
	GAZSI_GPU_FORMAT_BEGIN, /* stream reached the formatter (after output staging) */
	GAZSI_GPU_FORMAT_END,   /* formatter finished */
	GAZSI_GPU_BATCH_POINTS,
	GAZSI_GPU_RX_STOP = GAZSI_GPU_BATCH_POINTS, /* RX kernel exited */
	GAZSI_GPU_TX_STOP,      /* TX kernel exited */
	GAZSI_GPU_NET_RESUME,   /* RX stream reached the relaunched kernel */
	GAZSI_GPU_POINTS
};
#define GAZSI_NET_POINTS (GAZSI_GPU_POINTS - GAZSI_GPU_BATCH_POINTS)

/*
 * Estimated backlog of one RX queue at resume.
 *
 * Too low if RX stops first (complete = 0): in quiesce mode RX exits after the
 * burst that carried a request, so packets behind it stay queued. Too high by
 * whatever arrived between the relaunch and the return of the last burst
 * counted, which may wait for the receive timeout. Counts every packet on the
 * queue, not only requests. receives = 0: the queue returned no burst at all.
 */
struct gazsi_rx_backlog {
	uint32_t packets;
	uint32_t receives;
	uint32_t complete; /* 1 = a burst below the limit was seen */
};

/* The last network slices of one stream. Only the main loop launches and records. */
struct gazsi_slices {
	cudaEvent_t begin[GAZSI_STAGE_SLICES], end[GAZSI_STAGE_SLICES];
	uint32_t launched; /* running count */
};

struct gazsi_span {
	double begin_us, end_us;
};

struct gazsi_stage_record {
	uint64_t cpu_ns[GAZSI_CPU_POINTS]; /* 0 = point not reached */
	double gpu_us[GAZSI_GPU_POINTS];   /* NAN = not applicable */
	uint64_t origin_lo_ns;
	uint64_t origin_hi_ns;
	uint64_t staged_d2h_bytes;
	uint64_t staged_h2d_bytes;
	uint64_t request_id[GAZSI_STAGE_MAX_ITEMS];
	struct gazsi_batch_item item[GAZSI_STAGE_MAX_ITEMS];
	uint32_t batch_size;
	uint32_t net_gen; /* RX/TX launch whose exit preceded this batch */
	uint32_t resumed; /* 1 = RX/TX were relaunched after this batch */
	struct gazsi_rx_backlog rx_backlog[GAZSI_STAGE_MAX_RXQ]; /* at that relaunch */
	uint32_t net_slices[2];            /* RX, TX, while the model ran */
	double net_us[2], net_share;       /* RX, TX; NAN = no slices or too many */
};

struct gazsi_stage_trace {
	FILE *out;
	struct gazsi_stage_record *records;
	uint32_t count;
	uint64_t dropped;
	struct gazsi_stage_record *cur; /* batch in flight, NULL if not recorded */
	cudaEvent_t batch_ev[GAZSI_GPU_BATCH_POINTS];
	/*
	 * Two generations: the exit events of the previous launch are read back
	 * after the relaunch, so that reading them does not lengthen the pause.
	 */
	cudaEvent_t net_ev[2][GAZSI_NET_POINTS];
	uint32_t net_gen;
	struct gazsi_rx_backlog *rx_backlog;     /* host-mapped, written by RX */
	struct gazsi_stage_record *backlog_rec;  /* batch that relaunched RX, or NULL */
	int rx_paused;                           /* sliced: RX was kept off since its last slice */
	struct gazsi_slices slices[2];           /* RX, TX */
	uint32_t slices_from[2];                 /* running when the batch in flight began */
	struct gazsi_span span[2][GAZSI_STAGE_SLICES];
};

/* Implemented next to the RX kernel. Selects its counting variant from now on. */
#ifdef __cplusplus
extern "C"
#endif
int set_rx_backlog_estimate(struct gazsi_rx_backlog *host_mapped);

/* RX, one thread per queue, after every receive. `state` is device memory. */
__device__ static inline void gazsi_rx_backlog_add(struct gazsi_rx_backlog *state,
						   struct gazsi_rx_backlog *host_mapped,
						   uint32_t burst, uint32_t max_pkts)
{
	if (state->complete)
		return;
	state->packets += burst;
	state->receives++;
	state->complete = burst < max_pkts;
	*host_mapped = *state;
}

static inline uint64_t gazsi_stage_now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/*
 * Opens the output exclusively, so a bad path or an existing file is reported
 * before the run rather than after it. Returns NULL on failure.
 */
static inline struct gazsi_stage_trace *gazsi_stage_open(const char *path)
{
	struct gazsi_stage_trace *t = (struct gazsi_stage_trace *)calloc(1, sizeof(*t));
	const size_t bytes = (size_t)GAZSI_STAGE_CAPACITY * sizeof(*t->records);

	if (t == NULL)
		return NULL;
	t->records = (struct gazsi_stage_record *)malloc(bytes);
	if (t->records == NULL)
		goto fail;
	memset(t->records, 0xff, bytes); /* fault every page in now */

	for (int i = 0; i < GAZSI_GPU_BATCH_POINTS; i++)
		if (cudaEventCreate(&t->batch_ev[i]) != cudaSuccess)
			goto fail;
	for (int i = 0; i < 2 * GAZSI_NET_POINTS; i++)
		if (cudaEventCreate(&t->net_ev[i / GAZSI_NET_POINTS][i % GAZSI_NET_POINTS]) != cudaSuccess)
			goto fail;

	for (int i = 0; i < 2 * GAZSI_STAGE_SLICES; i++)
		if (cudaEventCreate(&t->slices[i % 2].begin[i / 2]) != cudaSuccess ||
		    cudaEventCreate(&t->slices[i % 2].end[i / 2]) != cudaSuccess)
			goto fail;

	if (cudaHostAlloc((void **)&t->rx_backlog, GAZSI_STAGE_MAX_RXQ * sizeof(*t->rx_backlog),
			  cudaHostAllocMapped) != cudaSuccess)
		goto fail;
	memset(t->rx_backlog, 0, GAZSI_STAGE_MAX_RXQ * sizeof(*t->rx_backlog));

	t->out = fopen(path, "wx");
	if (t->out == NULL)
		goto fail;
	return t;

fail:
	free(t->records);
	free(t);
	return NULL;
}

/*
 * Start the record of a batch whose membership is final. Request IDs are read
 * here because a slot may be reused as soon as it has been handed to TX.
 */
static inline void gazsi_stage_begin(struct gazsi_stage_trace *t, uint64_t claim_ns,
				     const struct inference_ring_buffer *ring,
				     const struct gazsi_batch_item *items, int batch_size)
{
	if (t == NULL)
		return;
	if (t->count == GAZSI_STAGE_CAPACITY || batch_size > GAZSI_STAGE_MAX_ITEMS) {
		__atomic_store_n(&t->cur, NULL, __ATOMIC_RELEASE);
		t->dropped++;
		return;
	}

	struct gazsi_stage_record *r = &t->records[t->count];
	memset(r, 0, sizeof(*r));
	r->cpu_ns[GAZSI_CPU_CLAIM] = claim_ns;
	r->cpu_ns[GAZSI_CPU_CLOSED] = gazsi_stage_now_ns();
	r->batch_size = (uint32_t)batch_size;
	r->net_gen = t->net_gen;
	for (int i = 0; i < batch_size; i++) {
		r->item[i] = items[i];
		r->request_id[i] = ring->slots[items[i].slot_index].request_id;
	}
	for (int s = 0; s < 2; s++) {
		uint32_t launched = __atomic_load_n(&t->slices[s].launched, __ATOMIC_ACQUIRE);
		t->slices_from[s] = launched - (launched != 0);
	}
	__atomic_store_n(&t->cur, r, __ATOMIC_RELEASE); /* the main loop looks at it */
}

/* Main loop, right before and after it launches a slice. tx: 0 = RX, 1 = TX. */
static inline void gazsi_stage_slice_begin(struct gazsi_stage_trace *t, int tx, cudaStream_t stream)
{
	if (t != NULL)
		cudaEventRecord(t->slices[tx].begin[t->slices[tx].launched % GAZSI_STAGE_SLICES], stream);
}

static inline void gazsi_stage_slice_end(struct gazsi_stage_trace *t, int tx, cudaStream_t stream)
{
	if (t == NULL)
		return;
	uint32_t n = t->slices[tx].launched;
	cudaEventRecord(t->slices[tx].end[n % GAZSI_STAGE_SLICES], stream);
	__atomic_store_n(&t->slices[tx].launched, n + 1, __ATOMIC_RELEASE);
}

/* Cut n spans to [from, to] in place and drop the empty ones; returns what is left. */
static inline int gazsi_spans_clip(struct gazsi_span *s, int n, double from, double to)
{
	int kept = 0;

	for (int i = 0; i < n; i++) {
		struct gazsi_span c = {fmax(s[i].begin_us, from), fmin(s[i].end_us, to)};
		if (c.end_us > c.begin_us)
			s[kept++] = c;
	}
	return kept;
}

static inline double gazsi_spans_sum(const struct gazsi_span *s, int n)
{
	double us = 0.0;

	for (int i = 0; i < n; i++)
		us += s[i].end_us - s[i].begin_us;
	return us;
}

/* Time covered by both a and b. Each is in order and does not overlap itself. */
static inline double gazsi_spans_common(const struct gazsi_span *a, int na, const struct gazsi_span *b, int nb)
{
	double us = 0.0;

	for (int i = 0, j = 0; i < na && j < nb; ) {
		us += fmax(0.0, fmin(a[i].end_us, b[j].end_us) - fmax(a[i].begin_us, b[j].begin_us));
		if (a[i].end_us < b[j].end_us)
			i++;
		else
			j++;
	}
	return us;
}

/* The slices launched since the batch began, against its model run. */
static inline void gazsi_stage_overlap(struct gazsi_stage_trace *t, struct gazsi_stage_record *r)
{
	const double from = r->gpu_us[GAZSI_GPU_MODEL_BEGIN], to = r->gpu_us[GAZSI_GPU_MODEL_END];
	int kept[2] = {0, 0};

	r->net_us[0] = r->net_us[1] = r->net_share = NAN;
	if (!(to > from) || (t->slices[0].launched == 0 && t->slices[1].launched == 0))
		return;
	for (int s = 0; s < 2; s++) {
		uint32_t launched = __atomic_load_n(&t->slices[s].launched, __ATOMIC_ACQUIRE);

		if (launched - t->slices_from[s] >= GAZSI_STAGE_SLICES)
			return; /* the first ones are overwritten */
		for (uint32_t k = t->slices_from[s]; k != launched; k++) {
			cudaEvent_t begin = t->slices[s].begin[k % GAZSI_STAGE_SLICES];
			cudaEvent_t end = t->slices[s].end[k % GAZSI_STAGE_SLICES];
			float b_ms, e_ms;

			if (cudaEventQuery(begin) != cudaSuccess ||
			    cudaEventElapsedTime(&b_ms, t->batch_ev[GAZSI_GPU_BEGIN], begin) != cudaSuccess)
				break;
			/* Still running now means it outlived the model */
			int ended = cudaEventQuery(end) == cudaSuccess &&
				    cudaEventElapsedTime(&e_ms, t->batch_ev[GAZSI_GPU_BEGIN], end) == cudaSuccess;
			t->span[s][kept[s]++] = (struct gazsi_span){b_ms * 1000.0, ended ? e_ms * 1000.0 : to};
		}
		kept[s] = gazsi_spans_clip(t->span[s], kept[s], from, to);
		r->net_us[s] = gazsi_spans_sum(t->span[s], kept[s]);
		r->net_slices[s] = (uint32_t)kept[s];
	}
	r->net_share = (r->net_us[0] + r->net_us[1] -
			gazsi_spans_common(t->span[0], kept[0], t->span[1], kept[1])) / (to - from);
}

/* Attach what RX counted since the last relaunch to the batch that relaunched it. */
static inline void gazsi_stage_take_backlog(struct gazsi_stage_trace *t)
{
	if (t->backlog_rec != NULL)
		memcpy(t->backlog_rec->rx_backlog, t->rx_backlog, sizeof(t->backlog_rec->rx_backlog));
	t->backlog_rec = NULL;
}

/* Main loop: a round without an RX slice because of the batch in flight. */
static inline void gazsi_stage_rx_paused(struct gazsi_stage_trace *t)
{
	if (t != NULL)
		t->rx_paused = 1;
}

/*
 * Main loop, before every RX slice; the last one has ended, so nothing writes to
 * rx_backlog now. After a pause a new count begins, for the batch in flight or,
 * between two batches, the last one. Otherwise the count of the last pause goes on.
 */
static inline void gazsi_stage_rx_slice(struct gazsi_stage_trace *t)
{
	if (t == NULL || !t->rx_paused)
		return;
	gazsi_stage_take_backlog(t);
	memset(t->rx_backlog, 0, GAZSI_STAGE_MAX_RXQ * sizeof(*t->rx_backlog));
	struct gazsi_stage_record *cur = __atomic_load_n(&t->cur, __ATOMIC_ACQUIRE);
	uint32_t count = __atomic_load_n(&t->count, __ATOMIC_ACQUIRE);
	if (t->dropped == 0)
		t->backlog_rec = cur != NULL ? cur : count > 0 ? &t->records[count - 1] : NULL;
	t->rx_paused = 0;
}

static inline void gazsi_stage_cpu(struct gazsi_stage_trace *t, enum gazsi_cpu_point point)
{
	if (t != NULL && t->cur != NULL)
		t->cur->cpu_ns[point] = gazsi_stage_now_ns();
}

/* Batch points only (below GAZSI_GPU_BATCH_POINTS). Asynchronous on `stream`. */
static inline void gazsi_stage_gpu(struct gazsi_stage_trace *t, enum gazsi_gpu_point point,
				   cudaStream_t stream)
{
	if (t != NULL && t->cur != NULL)
		cudaEventRecord(t->batch_ev[point], stream);
}

/* Call right before RX is launched, after its previous launch has exited. */
static inline void gazsi_stage_net_resume(struct gazsi_stage_trace *t, cudaStream_t rx)
{
	if (t == NULL)
		return;
	gazsi_stage_take_backlog(t);
	memset(t->rx_backlog, 0, GAZSI_STAGE_MAX_RXQ * sizeof(*t->rx_backlog));
	t->net_gen++;
	cudaEventRecord(t->net_ev[t->net_gen & 1][GAZSI_GPU_NET_RESUME - GAZSI_GPU_BATCH_POINTS], rx);
}

/* Call right after RX and TX were launched: these complete when they exit. */
static inline void gazsi_stage_net_launched(struct gazsi_stage_trace *t, cudaStream_t rx,
					    cudaStream_t tx)
{
	if (t == NULL)
		return;
	cudaEventRecord(t->net_ev[t->net_gen & 1][GAZSI_GPU_RX_STOP - GAZSI_GPU_BATCH_POINTS], rx);
	cudaEventRecord(t->net_ev[t->net_gen & 1][GAZSI_GPU_TX_STOP - GAZSI_GPU_BATCH_POINTS], tx);
}

/* Intersect every causal bound available on the CPU time of GAZSI_GPU_BEGIN. */
static inline void gazsi_stage_bound_origin(struct gazsi_stage_record *r)
{
	static const struct { int cpu, gpu; } upper[] = {
		{GAZSI_CPU_MODEL_SYNC, GAZSI_GPU_MODEL_END},
		{GAZSI_CPU_FORMAT_SYNC, GAZSI_GPU_FORMAT_END},
		{GAZSI_CPU_NET_SYNC, GAZSI_GPU_RX_STOP},
		{GAZSI_CPU_NET_SYNC, GAZSI_GPU_TX_STOP},
	};
	int64_t lo = (int64_t)r->cpu_ns[GAZSI_CPU_SUBMIT];
	int64_t hi = INT64_MAX;

	if (r->cpu_ns[GAZSI_CPU_RESUME_CALL] != 0 && !isnan(r->gpu_us[GAZSI_GPU_NET_RESUME])) {
		int64_t b = (int64_t)r->cpu_ns[GAZSI_CPU_RESUME_CALL] -
			    (int64_t)(r->gpu_us[GAZSI_GPU_NET_RESUME] * 1000.0);
		if (b > lo)
			lo = b;
	}
	for (size_t i = 0; i < sizeof(upper) / sizeof(upper[0]); i++) {
		if (r->cpu_ns[upper[i].cpu] == 0 || isnan(r->gpu_us[upper[i].gpu]))
			continue;
		int64_t b = (int64_t)r->cpu_ns[upper[i].cpu] -
			    (int64_t)(r->gpu_us[upper[i].gpu] * 1000.0);
		if (b < hi)
			hi = b;
	}
	r->origin_lo_ns = (uint64_t)lo;
	r->origin_hi_ns = (uint64_t)hi;
}

/*
 * Read the events back and keep the record. Call once the batch is published
 * and RX/TX are running again, so none of this delays the batch it describes.
 * `paused` is false when the network kernels stay resident.
 */
static inline void gazsi_stage_commit(struct gazsi_stage_trace *t, int paused)
{
	if (t == NULL || t->cur == NULL)
		return;

	struct gazsi_stage_record *r = t->cur;
	cudaEvent_t origin = t->batch_ev[GAZSI_GPU_BEGIN];
	r->resumed = t->net_gen != r->net_gen;

	for (int p = 0; p < GAZSI_GPU_POINTS; p++) {
		cudaEvent_t ev = NULL;
		float ms;

		if (p < GAZSI_GPU_BATCH_POINTS)
			ev = t->batch_ev[p];
		else if (p == GAZSI_GPU_NET_RESUME)
			ev = r->resumed ? t->net_ev[t->net_gen & 1][p - GAZSI_GPU_BATCH_POINTS] : NULL;
		else
			ev = paused ? t->net_ev[r->net_gen & 1][p - GAZSI_GPU_BATCH_POINTS] : NULL;

		if (ev != NULL && p == GAZSI_GPU_NET_RESUME)
			cudaEventSynchronize(ev); /* recorded moments ago on an idle stream */
		r->gpu_us[p] = (ev != NULL && cudaEventElapsedTime(&ms, origin, ev) == cudaSuccess)
				       ? (double)ms * 1000.0 : NAN;
	}
	gazsi_stage_bound_origin(r);
	gazsi_stage_overlap(t, r);
	if (r->resumed)
		t->backlog_rec = r;
	__atomic_store_n(&t->count, t->count + 1, __ATOMIC_RELEASE);
	__atomic_store_n(&t->cur, NULL, __ATOMIC_RELEASE);
}

/* Write the CSV and release everything. Call after the reader thread stopped. */
static inline int gazsi_stage_close(struct gazsi_stage_trace *t)
{
	static const char *const cpu_name[GAZSI_CPU_POINTS] = {
		"claim", "closed", "submit", "model_call", "model_return", "model_sync",
		"format_sync", "publish", "published", "net_sync", "resume_call", "resume_return",
	};
	static const char *const gpu_name[GAZSI_GPU_POINTS] = {
		"begin", "input_ready", "model_begin", "model_end", "format_begin", "format_end",
		"rx_stop", "tx_stop", "net_resume",
	};

	gazsi_stage_take_backlog(t);
	fprintf(t->out, "# gazsi_stage_trace v2 cpu_*_ns=CLOCK_MONOTONIC "
			"gpu_*_us=relative_to_gpu_begin records=%u dropped=%lu\n",
		t->count, (unsigned long)t->dropped);
	fprintf(t->out, "# rx_backlog_at_resume_est=ESTIMATE of packets queued when RX resumed at "
			"the end of this batch: slightly too high, as it counts what arrives during the "
			"last receive; complete=0 means a lower bound\n");
	fprintf(t->out, "batch,batch_size,resumed,net_gen");
	for (int p = 0; p < GAZSI_CPU_POINTS; p++)
		fprintf(t->out, ",cpu_%s_ns", cpu_name[p]);
	for (int p = 0; p < GAZSI_GPU_POINTS; p++)
		fprintf(t->out, ",gpu_%s_us", gpu_name[p]);
	fprintf(t->out, ",origin_lo_ns,origin_hi_ns,staged_d2h_bytes,staged_h2d_bytes,"
			"requests(id:slot:record),"
			"rx_backlog_at_resume_est(queue:packets:receives:complete),"
			"net_rx_us,net_rx_slices,net_tx_us,net_tx_slices,net_share\n");

	for (uint32_t b = 0; b < t->count; b++) {
		const struct gazsi_stage_record *r = &t->records[b];

		fprintf(t->out, "%u,%u,%u,%u", b, r->batch_size, r->resumed, r->net_gen);
		for (int p = 0; p < GAZSI_CPU_POINTS; p++) {
			if (r->cpu_ns[p] != 0)
				fprintf(t->out, ",%lu", (unsigned long)r->cpu_ns[p]);
			else
				fputc(',', t->out);
		}
		for (int p = 0; p < GAZSI_GPU_POINTS; p++) {
			if (!isnan(r->gpu_us[p]))
				fprintf(t->out, ",%.3f", r->gpu_us[p]);
			else
				fputc(',', t->out);
		}
		fprintf(t->out, ",%lu,%lu,%lu,%lu,", (unsigned long)r->origin_lo_ns,
			(unsigned long)r->origin_hi_ns, (unsigned long)r->staged_d2h_bytes,
			(unsigned long)r->staged_h2d_bytes);
		for (uint32_t i = 0; i < r->batch_size; i++)
			fprintf(t->out, "%s%lu:%u:%u", i ? ";" : "", (unsigned long)r->request_id[i],
				r->item[i].slot_index, r->item[i].record_index);
		fputc(',', t->out);
		for (int q = 0, n = 0; q < GAZSI_STAGE_MAX_RXQ; q++) {
			const struct gazsi_rx_backlog *l = &r->rx_backlog[q];

			if (l->receives != 0)
				fprintf(t->out, "%s%d:%u:%u:%u", n++ ? ";" : "", q, l->packets,
					l->receives, l->complete);
		}
		if (isnan(r->net_share))
			fprintf(t->out, ",,,,,\n");
		else
			fprintf(t->out, ",%.3f,%u,%.3f,%u,%.4f\n", r->net_us[0], r->net_slices[0],
				r->net_us[1], r->net_slices[1], r->net_share);
	}

	int failed = ferror(t->out);
	failed |= fclose(t->out);
	for (int i = 0; i < GAZSI_GPU_BATCH_POINTS; i++)
		cudaEventDestroy(t->batch_ev[i]);
	for (int i = 0; i < 2 * GAZSI_STAGE_SLICES; i++) {
		cudaEventDestroy(t->slices[i % 2].begin[i / 2]);
		cudaEventDestroy(t->slices[i % 2].end[i / 2]);
	}
	for (int i = 0; i < 2 * GAZSI_NET_POINTS; i++)
		cudaEventDestroy(t->net_ev[i / GAZSI_NET_POINTS][i % GAZSI_NET_POINTS]);
	/* rx_backlog is not freed: RX may still be running and writing to it */
	free(t->records);
	free(t);
	return failed ? -1 : 0;
}

#endif /* GAZSI_STAGE_TRACE_H */
