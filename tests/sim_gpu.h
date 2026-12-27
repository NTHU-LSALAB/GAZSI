/*
 * The batch code of inference/tensorrt.cu needs a GPU, a model and a clock. Here are simulated
 * ones for the tests that run it on the CPU; everything it starts is in log_ with its times.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#ifndef SIM_GPU_H
#define SIM_GPU_H

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "ring_buffer.h"
#include "gpu_pipeline.h"
#include "stage_trace.h"
#include "tensorrt.h"

static int checks, failures;
#define CHECK(ok, ...) do { checks++; if (!(ok)) { failures++; \
	printf("  FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* ---- the GPU: every call gets its begin and end when it is made ---- */
static uint64_t clock_ns;
static uint64_t slept_ns;       /* of it, the CPU was asleep */
static void (*on_time)();       /* called whenever time has passed */
static void pass(uint64_t ns) { clock_ns += ns; if (on_time) on_time(); }
static void pass_until(uint64_t ns) { while (clock_ns < ns) pass(std::min<uint64_t>(ns - clock_ns, 1000)); }
static uint32_t rnd(uint32_t n) { static uint32_t seed = 1; return (seed = seed * 1664525 + 1013904223) / 65536.0 / 65536.0 * n; }
static std::map<cudaStream_t, uint64_t> stream_end;
static std::map<cudaEvent_t, uint64_t> event_end;
struct work { std::string what; int set, size; uint64_t begin, end; };
static std::vector<work> log_;
static uint64_t jitter_ns;      /* a model run takes up to this much longer, */
static uint64_t extra_ns;       /* and this much in any case */
static cudaError_t gpu_error = cudaSuccess;
static uint64_t model_ns(int size) { return 2300000 + 500000 * size; }
static uint64_t run(const char *what, cudaStream_t s, int set, int size, uint64_t ns)
{
	uint64_t begin = std::max(stream_end[s], clock_ns);
	stream_end[s] = begin + ns;
	log_.push_back({what, set, size, begin, begin + ns});
	return begin + ns;
}
static uint64_t monotonic_ns() { return clock_ns; }
extern "C" {
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { event_end[e] = std::max(stream_end[s], clock_ns); return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t e) { pass(1000); return gpu_error ? gpu_error : clock_ns >= event_end[e] ? cudaSuccess : cudaErrorNotReady; }
cudaError_t cudaEventSynchronize(cudaEvent_t e) { pass_until(event_end[e]); return cudaSuccess; }
cudaError_t cudaEventElapsedTime(float *, cudaEvent_t, cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) { stream_end[s] = std::max(stream_end[s], event_end[e]); return cudaSuccess; }
cudaError_t cudaStreamQuery(cudaStream_t s) { pass(1000); return gpu_error ? gpu_error : clock_ns >= stream_end[s] ? cudaSuccess : cudaErrorNotReady; }
cudaError_t cudaStreamSynchronize(cudaStream_t s) { pass_until(stream_end[s]); return gpu_error; }
cudaError_t cudaGraphLaunch(cudaGraphExec_t g, cudaStream_t s)
{
	int id = (int)(intptr_t)g;
	run("model", s, id / 100, id % 100, model_ns(id % 100) + extra_ns + rnd(jitter_ns));
	return cudaSuccess;
}
}
#define WAKE_NS 90000 /* a sleep ends up to this much late */
static int usleep(unsigned us) { uint64_t ns = us * 1000 + rnd(WAKE_NS); slept_ns += ns; pass(ns); return 0; }
#define CUDA_CHECK(call) do { if ((call) != cudaSuccess) throw std::runtime_error(#call); } while (0)
#define MAX_BATCH_SIZE 8
#ifndef BATCH_MAX_SIZE
#define BATCH_MAX_SIZE 8
#endif
#define SEQUENCE_LENGTH 128
#define MAX_OUTPUT_DIM 768
struct engine_context { bool enqueueV3(cudaStream_t) { CHECK(false, "enqueueV3"); return true; } };
struct TensorRT_Context {
	std::vector<std::unique_ptr<engine_context>> contexts;
	bool output_is_next_token = false;
	int embedding_dim = 768;
	uint32_t *d_decode_offsets = nullptr; uint32_t decode_vocab_size = 0; char *d_decode_bytes = nullptr; uint32_t decode_bytes_size = 0;
};
static bool g_host_staging;
static uint64_t g_staged_requests;
struct BatchBuffers;
static int stage_through_host(void *, size_t, size_t, size_t, int, struct gazsi_stage_trace *) { CHECK(false, "host staging"); return 0; }
static int output_stride(const TensorRT_Context *) { return 768; }
static bool check_same_device(const struct inference_payload_plane *) { return true; }
static void init_batch_buffers() {}
static bool bind_tensors(TensorRT_Context *, engine_context *, BatchBuffers &, int) { return true; }
static int set_of(const void *p);
extern "C" int gazsi_launch_tokenize(const struct inference_payload_plane *, const struct gazsi_batch_item *, int n, void *ids, void *, int32_t *, int, void *s)
{ run("tokenize", (cudaStream_t)s, set_of(ids), n, 27000); return 0; }
extern "C" int gazsi_launch_format_results(struct inference_ring_buffer *, struct inference_payload_plane *, const struct gazsi_batch_item *, int n, const float *out, const int32_t *, int, int, long, void *s)
{ run("format", (cudaStream_t)s, set_of(out), n, 52000); return 0; }
extern "C" int gazsi_launch_format_next_tokens(struct inference_ring_buffer *, struct inference_payload_plane *, const struct gazsi_batch_item *, int n, const int64_t *out, const int32_t *, const uint32_t *, uint32_t, const char *, uint32_t, long, void *s)
{ run("format", (cudaStream_t)s, set_of(out), n, 52000); return 0; }

#endif
