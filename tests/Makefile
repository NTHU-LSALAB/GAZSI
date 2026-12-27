# SPDX-License-Identifier: BSD-3-Clause
# CPU checks. Simulation targets use the CUDA headers.
NVCC ?= $(shell command -v nvcc)
INCLUDES = -I../inference
.PHONY: all policy simulation clean
all: policy simulation device

policy: overlaptest
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror test_wait_policy.c -o test_wait_policy
	./test_wait_policy
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror test_wait_best.c -o test_wait_best -lm
	./test_wait_best

simulation: edgetest pairtest waittest dispatchtest bodytest

# Share of the model run covered by network slices. No GPU: the events are made up.
OVERLAPTEST = test_network_overlap
.PHONY: overlaptest
$(OVERLAPTEST): $(OVERLAPTEST).c ../inference/stage_trace.h
	$(CC) -std=gnu11 -O2 -Wall -Wextra $(INCLUDES) -I$(dir $(NVCC))../include -o $@ $< -lm

overlaptest: $(OVERLAPTEST)
	./$(OVERLAPTEST)

EDGETEST = test_edge_cases
.PHONY: edgetest
edge_cases.inc: ../inference/ring_buffer.cu ../main.c
	sed -n '/^__device__ void gpu_iq_push(/,/^}/p; /^__device__ int gpu_iq_pop(/,/^}/p' ../inference/ring_buffer.cu > $@
	sed -n '/^static bool env_on(/,/^}/p; s/^\tint packing_enabled = \(.*\);/static bool packing() { return \1; }/p; s/^\tif (\(.*"GAZSI_BATCH_TRACE".*\)) {/static bool batch_trace() { return \1; }/p; s/^\tif (\(.*"GAZSI_SLOT_TRACE".*\)) {/static bool slot_trace() { return \1; }/p' ../main.c >> $@
	sed -n '/^enum http_page_get {/,/^};/p' ../doca/defines.h >> $@
	sed -n '/^#define MAX_DATA_LEN/p; /^static void refuse_slot(/,/^}/p; /^static int append_slot_records(/,/^}/p; /^static int collect_ready_slots(/,/^}/p; /^static int collect_while_waiting(/,/^}/p' ../main.c >> $@
	sed -n '/^int publish_inference_result(/,/^}/p' ../inference/ring_buffer.cu | sed 's/publish_inference_result/real_publish/' > publish.inc
	sed -n '/^\t\t\tif (infer_rc != GAZSI_INFER_OK) {/,/^\t\t\t}/p' ../main.c > failed_batch.inc

$(EDGETEST): $(EDGETEST).cpp edge_cases.inc ../inference/ring_buffer.h
	$(CXX) -std=gnu++17 -O2 -Wall -I. $(INCLUDES) -o $@ $<

edgetest: $(EDGETEST)
	timeout 20 ./$(EDGETEST)

# Response bodies: the real kernels on the CPU. Needs the CUDA headers only.
# TABLE=<file> also checks every token of a GPT-2 decode table.
BODYTEST = test_response_body
.PHONY: bodytest
response_body.inc: ../inference/gpu_pipeline.cu ../kernels/tcp_rx.cu
	sed -n '/^#define \(GAZSI_JSON_\|FORMAT_THREADS\)/p; /^__constant__ static const char json_/,/;$$/p; /^__device__ static .*\(gazsi_item_valid\|dev_fetch_text\|dev_put_[a-z0-9]*\)(/,/^}/p; /^__global__ static void gazsi_\(format\|next_token_format\|static_response\)_kernel(/,/^}/p' $< > $@
	sed -n '/^static __device__ int extract_url_param(/,/^}/p' ../kernels/tcp_rx.cu >> $@

$(BODYTEST): $(BODYTEST).cpp response_body.inc ../kernels/http_post.cuh
	$(CXX) -std=gnu++17 -O2 -Wall -U_FORTIFY_SOURCE -I. $(INCLUDES) -I$(dir $(NVCC))../include -o $@ $<

bodytest: $(BODYTEST)
	./$(BODYTEST) $(TABLE)

# Batch overlap: order of the work on a simulated GPU. Needs the CUDA headers only.
PAIRTEST = test_batch_overlap
.PHONY: pairtest
batch_overlap.inc: ../inference/tensorrt.cu ../main.c
	sed -n '/^struct BatchBuffers {/,/^};/p; /^static BatchBuffers g_batch_buffers/,/^}/p; /^static bool graph_replay_enabled/,$$p' ../inference/tensorrt.cu > $@
	sed -n '/^struct batch_pair {/,/^};/p; /^static void network_leave(/,/^}/p; /^#define CLAIM_LATE_NS/p; /^static void batch_time_note(/,/^}/p; /^static uint64_t network_off_for(/,/^}/p; /^static int infer_overlapped(/,/^}/p' ../main.c >> $@

$(PAIRTEST): $(PAIRTEST).cpp batch_overlap.inc sim_gpu.h
	$(CXX) -std=gnu++17 -O2 -Wall -I. $(INCLUDES) -I$(dir $(NVCC))../include -o $@ $<

pairtest: $(PAIRTEST)
	./$(PAIRTEST)

# Waiting for the model: not late, and most of the time asleep. Same needs as pairtest.
WAITTEST = test_model_wait
.PHONY: waittest
$(WAITTEST): $(WAITTEST).cpp batch_overlap.inc sim_gpu.h
	$(CXX) -std=gnu++17 -O2 -Wall -I. $(INCLUDES) -I$(dir $(NVCC))../include -o $@ $<

waittest: $(WAITTEST)
	./$(WAITTEST)

# The dispatching thread under every combination of its switches. Same needs as pairtest.
# Prints the average batch size and how much of the time the thread was awake, per number of clients.
DISPATCHTEST = test_dispatch
.PHONY: dispatchtest
dispatch.inc: ../main.c batch_overlap.inc
	sed -n '/^static uint32_t pending_requests(/,/^}/p; /^static bool env_on(/,/^}/p; /^#define EWMA_ALPHA/p; /^#define MAX_DATA_LEN/p; /^#define ADAPTIVE_COLD_ROUNDS/p' ../main.c > $@
	sed -n '/^enum http_page_get {/,/^};/p' ../doca/defines.h >> $@
	echo '#define pending_requests(ring) (pass(20), pending_requests(ring))' >> $@
	sed -n '/^static void refuse_slot(/,/^}/p; /^static int append_slot_records(/,/^}/p; /^static int collect_ready_slots(/,/^}/p; /^static int collect_while_waiting(/,/^}/p; /^struct reader_thread_args {/,/^};/p' ../main.c >> $@
	sed 's/g_spin_wait/g_spin_in_model/g' batch_overlap.inc >> $@
	sed -n '/^static int answer_without_model(/,/^}/p; /^void\* simple_inference_reader(/,/^}/p' ../main.c >> $@
	echo 'static int read_switches(bool sliced_io, int packing_enabled) {' >> $@
	sed -n '/^\tconst char \*rule_env/,/^\tg_wait_conn = /p; /^\tg_spin_wait = /,/^\t\tenable_spin_wait()/p; /^\tconst char \*overlap_env/,/^\t\tenable_batch_overlap()/p' ../main.c >> $@
	echo '	return 0; }' >> $@

$(DISPATCHTEST): $(DISPATCHTEST).cpp dispatch.inc sim_gpu.h
	$(CXX) -std=gnu++17 -O2 -Wall -I. $(INCLUDES) -I$(dir $(NVCC))../include -o $@ $<

dispatchtest: $(DISPATCHTEST)
	./$(DISPATCHTEST)

# Device tests and the TCP header regression.
SM   ?= 70

CUDA_ARGS = -std=c++17 -Wno-deprecated-gpu-targets \
            -gencode arch=compute_$(SM),code=sm_$(SM)

TARGET  = test_gpu_pipeline
SOURCES = test_gpu_pipeline.cu ../inference/gpu_pipeline.cu

BENCH        = bench_dataplane
BENCH_SRCS   = bench_dataplane.cu ../inference/gpu_pipeline.cu
HDRTEST      = test_tcp_hdr
HDRTEST_SRCS = test_tcp_hdr.c

CLAIMTEST      = test_slot_claim
CLAIMTEST_SRCS = test_slot_claim.cu

DPDK_CFLAGS ?= $(shell pkg-config --cflags libdpdk 2>/dev/null)

.PHONY: device run sanitize bench hdrtest claimtest clean

device: run hdrtest claimtest repeattest tracetest

$(TARGET): $(SOURCES) ../inference/gpu_pipeline.h ../inference/ring_buffer.h
	$(NVCC) $(CUDA_ARGS) $(INCLUDES) -o $@ $(SOURCES)

run: $(TARGET)
	./$(TARGET)

# Data-plane overhead benchmark (device-resident vs host-staged).
# Excludes TensorRT inference; see the header comment in bench_dataplane.cu.
$(BENCH): $(BENCH_SRCS) ../inference/gpu_pipeline.h ../inference/ring_buffer.h
	$(NVCC) $(CUDA_ARGS) -O3 $(INCLUDES) -o $@ $(BENCH_SRCS)

bench: $(BENCH)
	./$(BENCH) $(ITERS) $(REPS)

# TCP header encoding regression (DOCA33-COMPAT edits in tcp/cpu_rss.c)
$(HDRTEST): $(HDRTEST_SRCS)
	$(CC) -std=gnu11 -O2 -Wall -Wextra $(DPDK_CFLAGS) -o $@ $(HDRTEST_SRCS)

hdrtest: $(HDRTEST)
	./$(HDRTEST)

# Slot ownership regression: a failed state CAS must not publish the slot.
# Covers both consumers (host request_queue, device response_queue).
$(CLAIMTEST): $(CLAIMTEST_SRCS) ../inference/slot_claim.h \
              ../inference/index_queue.h ../inference/ring_buffer.h \
              ../inference/tensorrt.h
	$(NVCC) $(CUDA_ARGS) $(INCLUDES) -o $@ $(CLAIMTEST_SRCS)

claimtest: $(CLAIMTEST)
	./$(CLAIMTEST)

sanitize: $(TARGET) $(CLAIMTEST)
	@for bin in $(TARGET) $(CLAIMTEST); do \
		for tool in memcheck racecheck initcheck; do \
			echo "=== compute-sanitizer --tool $$tool ./$$bin ==="; \
			$(dir $(NVCC))compute-sanitizer --tool $$tool --error-exitcode 1 ./$$bin \
				| tail -3 || exit 1; \
		done; \
	done

REPEATTEST = test_in_progress
TRACETEST = test_stage_trace
TRACETEST_SRCS = test_stage_trace.cu
.PHONY: repeattest tracetest
# Repeats of a request, many threads and two kernels at once. Needs a GPU, no NIC.
$(REPEATTEST): $(REPEATTEST).cu ../kernels/in_progress.cuh
	$(NVCC) -rdc=true $(CUDA_ARGS) $(INCLUDES) -I../kernels -o $@ $<

repeattest: $(REPEATTEST)
	./$(REPEATTEST)

# Per-batch stage trace: off path, clock alignment, pause bookkeeping, output.
$(TRACETEST): $(TRACETEST_SRCS) ../inference/stage_trace.h \
              ../inference/gpu_pipeline.h ../inference/ring_buffer.h
	$(NVCC) $(CUDA_ARGS) $(INCLUDES) -o $@ $(TRACETEST_SRCS)

tracetest: $(TRACETEST)
	./$(TRACETEST)

# Batched results must equal single-request results, on a real engine. Not part
# of `all`: needs ENGINE=<path> and the TensorRT runtime on LD_LIBRARY_PATH.
OUTPUTTEST      = test_batch_output
OUTPUTTEST_SRCS = test_batch_output.cu ../inference/gpu_pipeline.cu
TRT_ROOT       ?= $(TENSORRT_ROOT)

.PHONY: outputtest
$(OUTPUTTEST): $(OUTPUTTEST_SRCS) ../inference/tensorrt.cu ../inference/tensorrt.h \
               ../inference/gpu_pipeline.h ../inference/ring_buffer.h
	$(NVCC) $(CUDA_ARGS) $(INCLUDES) -I$(TRT_ROOT)/include/x86_64-linux-gnu \
		-o $@ $(OUTPUTTEST_SRCS) -L$(TRT_ROOT)/lib/x86_64-linux-gnu -lnvinfer

outputtest: $(OUTPUTTEST)
	./$(OUTPUTTEST) "$(ENGINE)"

clean:
	$(RM) $(REPEATTEST) $(TRACETEST) $(OUTPUTTEST)
	$(RM) $(TARGET) $(BENCH) $(HDRTEST) $(CLAIMTEST)
	$(RM) test_wait_policy test_wait_best $(OVERLAPTEST) $(EDGETEST) $(PAIRTEST) $(WAITTEST) $(DISPATCHTEST) $(BODYTEST)
	$(RM) edge_cases.inc publish.inc failed_batch.inc batch_overlap.inc dispatch.inc response_body.inc
