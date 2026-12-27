/*
 * GAZSI - Stage Trace Test
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Covers inference/stage_trace.h without DOCA or TensorRT:
 *
 *   1. off        a NULL trace makes every entry point a no-op
 *   2. output     an unusable or existing path is refused before the run
 *   3. alignment  the CPU interval for the GPU origin follows from causality
 *   4. batches    points are ordered, belong to the right RX/TX launch and to
 *                 the right requests; short dummy kernels stand in for RX/TX
 *   5. overflow   a full buffer drops records and says so
 *   6. network    how much of the model the RX and TX slices cover
 *
 * Requires a CUDA device.
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

#include "stage_trace.h"

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                       \
	do {                                                                   \
		g_checks++;                                                    \
		if (!(cond)) {                                                 \
			g_failures++;                                          \
			printf("  FAIL %s:%d: ", __FILE__, __LINE__);          \
			printf(__VA_ARGS__);                                   \
			printf("\n");                                          \
		}                                                              \
	} while (0)

#define CUDA_OK(call)                                                          \
	do {                                                                   \
		cudaError_t e = (call);                                        \
		if (e != cudaSuccess) {                                       \
			printf("FATAL %s:%d: %s\n", __FILE__, __LINE__,       \
			       cudaGetErrorString(e));                        \
			exit(1);                                              \
		}                                                              \
	} while (0)

/* Runs until the host raises the flag, like RX and TX do under quiesce. */
__global__ static void wait_for_exit(volatile uint32_t *exit_cond)
{
	while (*exit_cond == 0)
		;
}

/* Stands in for the model and for the network slices */
__global__ static void busy(long long cycles)
{
	long long start = clock64();

	while (clock64() - start < cycles)
		;
}

static char g_path[256];

/* The value of a named column. Values never contain a comma. */
static const char *column(const char *header, const char *row, const char *name)
{
	static char value[1024];
	size_t len = strcspn(header, ",\n");

	while (strlen(name) != len || strncmp(header, name, len) != 0) {
		row = strchr(row, ',');
		if (header[len] != ',' || row == NULL)
			return "(no such column)";
		row++;
		header += len + 1;
		len = strcspn(header, ",\n");
	}
	snprintf(value, sizeof(value), "%.*s", (int)strcspn(row, ",\n"), row);
	return value;
}

static const char *const net_columns[] = {"net_rx_us", "net_rx_slices", "net_tx_us", "net_tx_slices", "net_share"};

static void test_off(void)
{
	printf("off: NULL trace\n");
	gazsi_stage_begin(NULL, 1, NULL, NULL, 1);
	gazsi_stage_cpu(NULL, GAZSI_CPU_SUBMIT);
	gazsi_stage_gpu(NULL, GAZSI_GPU_BEGIN, NULL);
	gazsi_stage_net_resume(NULL, NULL);
	gazsi_stage_net_launched(NULL, NULL, NULL);
	gazsi_stage_commit(NULL, 1);
	CHECK(cudaGetLastError() == cudaSuccess, "NULL trace reached CUDA");
}

static void test_open(void)
{
	printf("output: refused before the run\n");
	CHECK(gazsi_stage_open("/nonexistent-dir/trace.csv") == NULL, "bad path accepted");

	FILE *f = fopen(g_path, "w");
	fputs("keep", f);
	fclose(f);
	CHECK(gazsi_stage_open(g_path) == NULL, "existing file accepted");
	char buf[8] = {0};
	f = fopen(g_path, "r");
	CHECK(fread(buf, 1, 4, f) == 4 && strcmp(buf, "keep") == 0, "existing file modified");
	fclose(f);
	unlink(g_path);
}

static void test_bounds(void)
{
	printf("alignment: causal interval\n");
	struct gazsi_stage_record r;
	memset(&r, 0, sizeof(r));
	for (int p = 0; p < GAZSI_GPU_POINTS; p++)
		r.gpu_us[p] = NAN;

	/* Only the two batch syncs: the tighter one wins */
	r.cpu_ns[GAZSI_CPU_SUBMIT] = 1000000;
	r.cpu_ns[GAZSI_CPU_MODEL_SYNC] = 3020000;
	r.gpu_us[GAZSI_GPU_MODEL_END] = 2000.0;
	r.cpu_ns[GAZSI_CPU_FORMAT_SYNC] = 3310000;
	r.gpu_us[GAZSI_GPU_FORMAT_END] = 2300.0;
	gazsi_stage_bound_origin(&r);
	CHECK(r.origin_lo_ns == 1000000, "lo=%lu", (unsigned long)r.origin_lo_ns);
	CHECK(r.origin_hi_ns == 1010000, "hi=%lu", (unsigned long)r.origin_hi_ns);

	/* The relaunch adds a lower bound, an RX exit before the origin an upper one */
	r.cpu_ns[GAZSI_CPU_RESUME_CALL] = 3404000;
	r.gpu_us[GAZSI_GPU_NET_RESUME] = 2400.0;
	r.cpu_ns[GAZSI_CPU_NET_SYNC] = 958000;
	r.gpu_us[GAZSI_GPU_RX_STOP] = -50.0;
	gazsi_stage_bound_origin(&r);
	CHECK(r.origin_lo_ns == 1004000, "lo=%lu", (unsigned long)r.origin_lo_ns);
	CHECK(r.origin_hi_ns == 1008000, "hi=%lu", (unsigned long)r.origin_hi_ns);
}

static void run_batch(struct gazsi_stage_trace *t, cudaStream_t s,
		      const struct inference_ring_buffer *ring,
		      const struct gazsi_batch_item *items, int n)
{
	gazsi_stage_begin(t, gazsi_stage_now_ns(), ring, items, n);
	gazsi_stage_cpu(t, GAZSI_CPU_SUBMIT);
	for (int p = 0; p < GAZSI_GPU_BATCH_POINTS; p++)
		gazsi_stage_gpu(t, (enum gazsi_gpu_point)p, s);
	CUDA_OK(cudaStreamSynchronize(s));
	gazsi_stage_cpu(t, GAZSI_CPU_FORMAT_SYNC);
}

static void test_batches(void)
{
	printf("batches: order, launches and requests\n");
	struct gazsi_stage_trace *t = gazsi_stage_open(g_path);
	CHECK(t != NULL, "open failed");
	if (t == NULL)
		return;

	struct inference_ring_buffer *ring;
	uint32_t *exit_cond;
	cudaStream_t s, rx, tx;
	CUDA_OK(cudaHostAlloc(&ring, sizeof(*ring), cudaHostAllocMapped));
	memset(ring, 0, sizeof(*ring));
	CUDA_OK(cudaHostAlloc(&exit_cond, sizeof(*exit_cond), cudaHostAllocMapped));
	CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
	CUDA_OK(cudaStreamCreateWithFlags(&rx, cudaStreamNonBlocking));
	CUDA_OK(cudaStreamCreateWithFlags(&tx, cudaStreamNonBlocking));
	ring->slots[7].request_id = 41;
	ring->slots[9].request_id = 42;
	struct gazsi_batch_item items[3] = {{7, 0, 0, 5}, {9, 0, 0, 5}, {9, 1, 5, 5}};

	*(volatile uint32_t *)exit_cond = 0;
	wait_for_exit<<<1, 1, 0, rx>>>(exit_cond);
	wait_for_exit<<<1, 1, 0, tx>>>(exit_cond);
	gazsi_stage_net_launched(t, rx, tx);
	usleep(2000);
	*(volatile uint32_t *)exit_cond = 1;
	CUDA_OK(cudaStreamSynchronize(rx));
	CUDA_OK(cudaStreamSynchronize(tx));

	/* Batch 0: backlog, RX/TX stay stopped */
	run_batch(t, s, ring, items, 1);
	gazsi_stage_cpu(t, GAZSI_CPU_NET_SYNC);
	gazsi_stage_commit(t, 1);

	/* Batch 1: same pause, RX/TX relaunched 5 ms later */
	run_batch(t, s, ring, items, 3);
	gazsi_stage_cpu(t, GAZSI_CPU_NET_SYNC);
	usleep(5000);
	*(volatile uint32_t *)exit_cond = 0;
	gazsi_stage_cpu(t, GAZSI_CPU_RESUME_CALL);
	gazsi_stage_net_resume(t, rx);
	wait_for_exit<<<1, 1, 0, rx>>>(exit_cond);
	wait_for_exit<<<1, 1, 0, tx>>>(exit_cond);
	gazsi_stage_net_launched(t, rx, tx);
	gazsi_stage_commit(t, 1); /* must not wait for the running kernels */
	*(volatile uint32_t *)exit_cond = 1;
	CUDA_OK(cudaStreamSynchronize(rx));
	CUDA_OK(cudaStreamSynchronize(tx));

	/* Batch 2: network kernels resident, so no pause to report */
	run_batch(t, s, ring, items, 1);
	gazsi_stage_commit(t, 0);
	CHECK(cudaGetLastError() == cudaSuccess, "CUDA error during the trace");
	CHECK(t->count == 3 && t->dropped == 0, "count=%u", t->count);

	const struct gazsi_stage_record *r = t->records;
	for (int b = 0; b < 3; b++) {
		CHECK(r[b].gpu_us[GAZSI_GPU_BEGIN] == 0.0, "batch %d: origin not zero", b);
		for (int p = 1; p < GAZSI_GPU_BATCH_POINTS; p++)
			CHECK(r[b].gpu_us[p] >= r[b].gpu_us[p - 1], "batch %d: point %d out of order", b, p);
		/* Event timestamps resolve to about 0.5 us, so allow one tick each side */
		CHECK(r[b].origin_lo_ns <= r[b].origin_hi_ns + 1000, "batch %d: empty interval %ld", b,
		      (long)(r[b].origin_hi_ns - r[b].origin_lo_ns));
	}
	CHECK(r[0].resumed == 0 && isnan(r[0].gpu_us[GAZSI_GPU_NET_RESUME]), "batch 0: resumed");
	CHECK(r[1].resumed == 1 && r[1].net_gen == r[0].net_gen, "batch 1: wrong launch");
	CHECK(r[2].net_gen == r[1].net_gen + 1, "batch 2: wrong launch");
	/* The exit precedes both batches, and further back for the later one */
	CHECK(r[0].gpu_us[GAZSI_GPU_RX_STOP] < 0.0 &&
	      r[1].gpu_us[GAZSI_GPU_RX_STOP] < r[0].gpu_us[GAZSI_GPU_RX_STOP],
	      "RX exit at %.1f and %.1f us", r[0].gpu_us[GAZSI_GPU_RX_STOP], r[1].gpu_us[GAZSI_GPU_RX_STOP]);
	CHECK(r[1].gpu_us[GAZSI_GPU_TX_STOP] < 0.0, "TX exit after the batch");
	CHECK(r[1].gpu_us[GAZSI_GPU_NET_RESUME] >= 5000.0, "resume at %.1f us, slept 5000",
	      r[1].gpu_us[GAZSI_GPU_NET_RESUME]);
	CHECK(isnan(r[2].gpu_us[GAZSI_GPU_RX_STOP]) && isnan(r[2].gpu_us[GAZSI_GPU_TX_STOP]),
	      "resident batch reports a pause");

	/* A full buffer: the batch is counted, nothing is written past the end */
	t->count = GAZSI_STAGE_CAPACITY;
	run_batch(t, s, ring, items, 1);
	gazsi_stage_commit(t, 1);
	CHECK(t->count == GAZSI_STAGE_CAPACITY && t->dropped == 1, "overflow not counted");
	t->count = 3;

	CHECK(gazsi_stage_close(t) == 0, "close failed");

	FILE *f = fopen(g_path, "r");
	char line[4096], header[4096] = "";
	int rows = 0, columns = 0;
	while (fgets(line, sizeof(line), f)) {
		int commas = 0;
		for (char *c = line; *c; c++)
			commas += *c == ',';
		if (line[0] == '#') {
			CHECK(strstr(line, "records=3 dropped=1") != NULL ||
			      strstr(line, "ESTIMATE of packets queued when RX resumed") != NULL, "comment: %s", line);
		} else if (header[0] == '\0') {
			strcpy(header, line);
			columns = commas;
		} else {
			CHECK(commas == columns, "row %d has %d commas, header %d", rows, commas, columns);
			if (rows == 1)
				CHECK(strcmp(column(header, line, "requests(id:slot:record)"), "41:7:0;42:9:0;42:9:1") == 0,
				      "requests: %s", line);
			for (int i = 0; i < 5; i++)
				CHECK(column(header, line, net_columns[i])[0] == '\0', "row %d: %s without slices: %s",
				      rows, net_columns[i], line);
			rows++;
		}
	}
	CHECK(rows == 3, "%d rows", rows);
	fclose(f);
	unlink(g_path);

	cudaStreamDestroy(s);
	cudaStreamDestroy(rx);
	cudaStreamDestroy(tx);
	cudaFreeHost(exit_cond);
	cudaFreeHost(ring);
}

/* Stands in for the RX kernel: one queue per thread, -1 ends its bursts */
__device__ struct gazsi_rx_backlog g_state[GAZSI_STAGE_MAX_RXQ];
__global__ void receive_bursts(struct gazsi_rx_backlog *host_mapped, const int *bursts, int per_queue)
{
	int q = threadIdx.x;

	g_state[q] = {0, 0, 0};
	for (int i = 0; i < per_queue && bursts[q * per_queue + i] >= 0; i++)
		gazsi_rx_backlog_add(&g_state[q], &host_mapped[q], bursts[q * per_queue + i], 64);
}

static void test_backlog(void)
{
	printf("backlog: estimate at resume, attributed to the batch that resumed\n");
	struct gazsi_stage_trace *t = gazsi_stage_open(g_path);
	struct inference_ring_buffer *ring;
	cudaStream_t s, rx;
	int *bursts;
	CHECK(t != NULL, "open failed");
	if (t == NULL)
		return;
	CUDA_OK(cudaHostAlloc(&ring, sizeof(*ring), cudaHostAllocMapped));
	memset(ring, 0, sizeof(*ring));
	CUDA_OK(cudaHostAlloc(&bursts, 16 * sizeof(int), cudaHostAllocMapped));
	CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
	CUDA_OK(cudaStreamCreateWithFlags(&rx, cudaStreamNonBlocking));
	struct gazsi_batch_item item = {3, 0, 0, 5};

	static const int plan[3][16] = {
		/* q0 drains, q1 is cut short by a request, q2 times out empty, q3 returns nothing */
		{64, 64, 10, 64, 64, -1, 0, 0, 0, -1, 0, 0, -1, 0, 0, 0},
		{5, -1, 0, 0, 5, -1, 0, 0, 5, -1, 0, 0, 5, -1, 0, 0},
		{-1, 0, 0, 0, 7, -1, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0},
	};
	for (int b = 0; b < 3; b++) {
		run_batch(t, s, ring, &item, 1);
		gazsi_stage_net_resume(t, rx);
		memcpy(bursts, plan[b], sizeof(plan[b]));
		receive_bursts<<<1, GAZSI_STAGE_MAX_RXQ, 0, rx>>>(t->rx_backlog, bursts, 4);
		gazsi_stage_net_launched(t, rx, rx);
		if (b != 1) /* batch 1 fails: RX resumes, the record is not kept */
			gazsi_stage_commit(t, 1);
		CUDA_OK(cudaStreamSynchronize(rx));
	}
	CHECK(t->count == 2, "count=%u", t->count);
	CHECK(gazsi_stage_close(t) == 0, "close failed");

	FILE *f = fopen(g_path, "r");
	static const char *const want[2] = {"0:138:3:1;1:64:1:0;2:0:1:1", "1:7:1:1"};
	char line[4096], header[4096] = "";
	int rows = 0;
	while (fgets(line, sizeof(line), f)) {
		if (line[0] == '#')
			continue;
		if (header[0] == '\0') {
			strcpy(header, line);
			continue;
		}
		CHECK(rows < 2 && strcmp(column(header, line, "rx_backlog_at_resume_est(queue:packets:receives:complete)"), want[rows]) == 0, "row %d: %s", rows, line);
		rows++;
	}
	CHECK(rows == 2, "%d rows", rows);
	fclose(f);
	unlink(g_path);
	cudaStreamDestroy(s);
	cudaStreamDestroy(rx);
	cudaFreeHost(bursts);
	cudaFreeHost(ring);
}

/* Batch 0: the RX slice ends before the model starts. Batch 1: it outlasts the model. */
static void test_network(void)
{
	printf("network: share of the model covered by slices\n");
	struct gazsi_stage_trace *t = gazsi_stage_open(g_path);
	struct inference_ring_buffer *ring;
	cudaStream_t s, rx;
	CHECK(t != NULL, "open failed");
	if (t == NULL)
		return;
	CUDA_OK(cudaHostAlloc(&ring, sizeof(*ring), cudaHostAllocMapped));
	memset(ring, 0, sizeof(*ring));
	CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
	CUDA_OK(cudaStreamCreateWithFlags(&rx, cudaStreamNonBlocking));
	struct gazsi_batch_item item = {3, 0, 0, 5};

	for (int b = 0; b < 2; b++) {
		gazsi_stage_begin(t, gazsi_stage_now_ns(), ring, &item, 1);
		gazsi_stage_slice_begin(t, 0, rx);
		busy<<<1, 1, 0, rx>>>(b == 0 ? 1000 : 40000000);
		gazsi_stage_slice_end(t, 0, rx);
		if (b == 0)
			CUDA_OK(cudaStreamSynchronize(rx));
		usleep(2000);
		gazsi_stage_cpu(t, GAZSI_CPU_SUBMIT);
		for (int p = 0; p < GAZSI_GPU_BATCH_POINTS; p++) {
			gazsi_stage_gpu(t, (enum gazsi_gpu_point)p, s);
			if (p == GAZSI_GPU_MODEL_BEGIN)
				busy<<<1, 1, 0, s>>>(2000000);
		}
		CUDA_OK(cudaStreamSynchronize(s));
		gazsi_stage_cpu(t, GAZSI_CPU_FORMAT_SYNC);
		gazsi_stage_commit(t, 0);
		CUDA_OK(cudaStreamSynchronize(rx));
	}
	CHECK(gazsi_stage_close(t) == 0, "close failed");

	FILE *f = fopen(g_path, "r");
	char line[4096], header[4096] = "";
	int rows = 0;
	while (fgets(line, sizeof(line), f)) {
		if (line[0] == '#')
			continue;
		if (header[0] == '\0') {
			strcpy(header, line);
			continue;
		}
		double v[5], model = atof(column(header, line, "gpu_model_end_us"));
		model -= atof(column(header, line, "gpu_model_begin_us"));
		for (int i = 0; i < 5; i++)
			v[i] = atof(column(header, line, net_columns[i]));
		CHECK(model > 500.0, "row %d: model %.1f us", rows, model);
		CHECK(fabs(v[0] - rows * model) < 1.0 && v[1] == rows, "row %d: rx %.1f us, %g slices", rows, v[0], v[1]);
		CHECK(v[2] == 0.0 && v[3] == 0.0, "row %d: tx %.1f us, %g slices", rows, v[2], v[3]);
		CHECK(fabs(v[4] - rows) < 0.001, "row %d: share %.4f", rows, v[4]);
		rows++;
	}
	CHECK(rows == 2, "%d rows", rows);
	fclose(f);
	unlink(g_path);
	cudaStreamDestroy(s);
	cudaStreamDestroy(rx);
	cudaFreeHost(ring);
}

int main(void)
{
	int dev = 0;
	if (cudaGetDevice(&dev) != cudaSuccess) {
		printf("No CUDA device available\n");
		return 77; /* skip */
	}
	const char *dir = getenv("TMPDIR");
	snprintf(g_path, sizeof(g_path), "%s/gazsi_stage_trace_%d.csv", dir ? dir : "/tmp", (int)getpid());

	test_off();
	test_open();
	test_bounds();
	test_batches();
	test_backlog();
	test_network();

	printf("\n%d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
