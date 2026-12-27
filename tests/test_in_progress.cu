/*
 * Requests in progress on the GPU: receive threads that see the same request at once, requests
 * that meet in one set, and responses that end requests meanwhile.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * make repeattest NVCC=<cuda>/bin/nvcc
 */
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include "in_progress.cuh"

#define THREADS 512 /* as many as receive one queue */
#define BLOCKS  2
#define ROUNDS  300

__device__ struct in_progress_set g_in_progress[IN_PROGRESS_SETS];
__device__ uint32_t g_rx_drained[2];

#define CUDA_OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
	printf("FATAL line %d: %s\n", __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static __device__ struct request_id request(uint32_t client, uint32_t end)
{
	uint16_t port = 1024 + (client & 0x3fff);
	return {0x0a00000au + (client >> 14 << 24), 0x0700000au, (uint16_t)(port << 8 | port >> 8), 0x991f, end};
}

/* Each thread asks once. copies threads share a request: taken[] counts how often it was taken */
__global__ void begin_all(int copies, uint32_t end, int *taken)
{
	int i = blockIdx.x * THREADS + threadIdx.x, which = i / copies;
	struct request_id id = request(which, end);

	__syncthreads();
	if (request_begins(&id, blockIdx.x))
		atomicAdd(&taken[which], 1);
}

__global__ void end_all(int n, uint32_t end)
{
	int i = blockIdx.x * THREADS + threadIdx.x;
	if (i < n) {
		struct request_id id = request(i, end);
		request_answered(&id);
	}
}

/* One lane per warp, as the transmit kernel: ends every request as soon as it is taken */
__global__ void answer_as_they_come(volatile int *posted, int n)
{
	for (int i = threadIdx.x / 32; threadIdx.x % 32 == 0 && i < n; i += blockDim.x / 32) {
		while (posted[i] == 0)
			;
		struct request_id id = request(i, 7);
		request_answered(&id);
	}
}

__global__ void post_as_they_come(volatile int *posted, int n)
{
	for (int i = threadIdx.x; i < n; i += blockDim.x) {
		struct request_id id = request(i, 7);
		if (request_begins(&id, blockIdx.x))
			posted[i] = 1;
		else
			posted[i] = -1;
	}
}

__global__ void left(int *n)
{
	int k = 0;
	for (int q = 0; q < BLOCKS * 2; q++)
		rx_queue_drained(q % BLOCKS);
	for (int s = 0; s < IN_PROGRESS_SETS; s++) {
		k += g_in_progress[s].locked != 0;
		for (int i = 0; i < IN_PROGRESS_WAYS; i++)
			k += g_in_progress[s].notes[i].id.client_port != 0 && !note_is_over(&g_in_progress[s].notes[i]);
	}
	*n = k;
}

int main()
{
	const int all = BLOCKS * THREADS;
	int *dev, host[16384], failures = 0, checks = 0, notes;
	cudaStream_t rx, tx;

	CUDA_OK(cudaMalloc(&dev, sizeof(host)));
	CUDA_OK(cudaStreamCreate(&rx));
	CUDA_OK(cudaStreamCreate(&tx));
	auto nothing_left = [&](const char *when) {
		left<<<1, 1>>>(dev);
		CUDA_OK(cudaMemcpy(&notes, dev, sizeof(int), cudaMemcpyDeviceToHost));
		checks++;
		if (notes) { failures++; printf("  FAIL %s: %d notes or locks left\n", when, notes); }
	};
	/* Up to all 64 packets of a burst are the same request; other requests at the same time */
	for (int copies : {1, 2, 8, 64}) {
		long none = 0, twice = 0;
		for (int round = 0; round < ROUNDS; round++) {
			CUDA_OK(cudaMemset(dev, 0, sizeof(host)));
			begin_all<<<BLOCKS, THREADS>>>(copies, round, dev);
			end_all<<<BLOCKS, THREADS>>>(all / copies, round);
			begin_all<<<BLOCKS, THREADS>>>(copies, round, dev); /* repeats that are read after the response */
			CUDA_OK(cudaMemcpy(host, dev, sizeof(host), cudaMemcpyDeviceToHost));
			for (int i = 0; i < all / copies; i++) { none += host[i] == 0; twice += host[i] > 1; }
			left<<<1, 1>>>(dev);
			CUDA_OK(cudaDeviceSynchronize());
		}
		checks++;
		if (none || (twice && copies > 1)) failures++; /* 1024 at once: a few find their set full */
		printf("%3d copies: %ld of %d requests dropped, %ld taken more than once\n",
		       copies, none, ROUNDS * all / copies, twice);
		nothing_left("after a burst");
	}
	/*
	 * Requests come and end in two kernels at once; a request may not be lost, nor a note stay.
	 * Both are loaded first: loading waits for the running kernel, which would wait for the other.
	 */
	answer_as_they_come<<<1, 128, 0, tx>>>(dev, 0);
	post_as_they_come<<<1, THREADS, 0, rx>>>(dev, 0);
	for (int round = 0; round < 50; round++) {
		const int n = 16384;
		CUDA_OK(cudaMemset(dev, 0, sizeof(host)));
		answer_as_they_come<<<1, 128, 0, tx>>>(dev, n);
		post_as_they_come<<<1, THREADS, 0, rx>>>(dev, n);
		CUDA_OK(cudaDeviceSynchronize());
		CUDA_OK(cudaMemcpy(host, dev, sizeof(host), cudaMemcpyDeviceToHost));
		int lost = 0;
		for (int i = 0; i < n; i++) lost += host[i] != 1;
		checks++;
		if (lost) { failures++; printf("  FAIL %d of %d requests dropped\n", lost, n); }
		nothing_left("after two kernels");
	}
	printf("two kernels: 50 rounds of 16384 requests\n%d checks, %d failures\n", checks, failures);
	return failures != 0;
}
