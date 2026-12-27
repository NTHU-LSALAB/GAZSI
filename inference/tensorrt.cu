/*
 * GPU Packet Processing - TensorRT Inference Runner
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "tensorrt.h"
#include "ring_buffer.h"
#include "gpu_pipeline.h"
#include "stage_trace.h"
#include <iostream>
#include <time.h>
#include <unistd.h>
#include <fstream>
#include <vector>
#include <memory>
#include <thread>
#include <chrono>
#include <sstream>
#include <cstdlib>
#include <cstring>  // for memset, memcpy (pinned memory optimization)
#include "NvInfer.h"
#include <cuda_runtime_api.h>

// Buffer allocation uses MAX_OUTPUT_DIM (vocab_size for decoders); runtime uses model->embedding_dim
#ifndef SEQUENCE_LENGTH /* input length the engine was built for */
#define SEQUENCE_LENGTH 128
#endif
#define MAX_OUTPUT_DIM 32768
#define NUM_CONTEXTS 4

// Context Pool: Pre-allocated GPU buffers + Pinned Host Memory per execution context
struct ContextBuffers {
    // GPU device memory
    void *d_input_ids;
    void *d_attention_mask;
    void *d_token_type_ids;
    void *d_output;
    void *d_pooler_output;
    void *d_position_ids;

    // Pinned host memory (for fast DMA transfer)
    int64_t *h_input_ids;
    int64_t *h_attention_mask;
    float *h_output;
    int64_t *h_position_ids;

    // Dedicated CUDA stream for async operations
    cudaStream_t stream;
};

static std::vector<ContextBuffers> g_context_buffers(NUM_CONTEXTS);


extern "C" int init_tensorrt_gpu_buffers(int gpu_id) {
    cudaSetDevice(gpu_id);
    size_t input_size = SEQUENCE_LENGTH * sizeof(int64_t);
    size_t output_size = SEQUENCE_LENGTH * MAX_OUTPUT_DIM * sizeof(float);
    size_t pooler_size = MAX_OUTPUT_DIM * sizeof(float);

    // Allocate GPU buffers + Pinned Host Memory for Context Pool
    for (int i = 0; i < NUM_CONTEXTS; i++) {
        // 1. Allocate GPU device memory
        if (cudaMalloc(&g_context_buffers[i].d_input_ids, input_size) != cudaSuccess ||
            cudaMalloc(&g_context_buffers[i].d_attention_mask, input_size) != cudaSuccess ||
            cudaMalloc(&g_context_buffers[i].d_token_type_ids, input_size) != cudaSuccess ||
            cudaMalloc(&g_context_buffers[i].d_output, output_size) != cudaSuccess ||
            cudaMalloc(&g_context_buffers[i].d_pooler_output, pooler_size) != cudaSuccess ||
            cudaMalloc(&g_context_buffers[i].d_position_ids, sizeof(int64_t)) != cudaSuccess) {
            fprintf(stderr, "[TensorRT] Failed to allocate GPU buffers for context %d\n", i);
            return -1;
        }

        // 2. Allocate Pinned Host Memory (for fast DMA)
        if (cudaHostAlloc(&g_context_buffers[i].h_input_ids, input_size, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&g_context_buffers[i].h_attention_mask, input_size, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&g_context_buffers[i].h_output, MAX_OUTPUT_DIM * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&g_context_buffers[i].h_position_ids, sizeof(int64_t), cudaHostAllocDefault) != cudaSuccess) {
            fprintf(stderr, "[TensorRT] Failed to allocate pinned host memory for context %d\n", i);
            return -1;
        }

        // 3. Create dedicated CUDA stream
        if (cudaStreamCreateWithFlags(&g_context_buffers[i].stream, cudaStreamNonBlocking) != cudaSuccess) {
            fprintf(stderr, "[TensorRT] Failed to create CUDA stream for context %d\n", i);
            return -1;
        }

        // Initialize token_type_ids to 0
        if (cudaMemset(g_context_buffers[i].d_token_type_ids, 0, input_size) != cudaSuccess) {
            fprintf(stderr, "[TensorRT] Failed to initialize token_type_ids for context %d\n", i);
            return -1;
        }

        fprintf(stderr, "[CONTEXT_POOL] Context %d: GPU buffers + pinned memory + stream (input=%zu, output=%zu)\n",
                i, input_size, output_size);
    }

    fprintf(stderr, "[TensorRT] GPU buffers pre-allocated (%d contexts)\n", NUM_CONTEXTS);
    return 0;
}

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " << cudaGetErrorString(err) << std::endl; \
            throw std::runtime_error("CUDA error"); \
        } \
    } while(0)

// Simple logger for TensorRT messages
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        // Suppress info-level messages
        if (severity <= Severity::kWARNING) {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
};

/*
 * Warmup Tokenization
 *
 * Simple word-based tokenization for MiniLM model
 * Format: [CLS] word1 word2 ... wordN [SEP] [PAD] [PAD] ...
 *
 * WARMUP PATH ONLY. Request tokenization happens on the GPU against
 * device-resident payload (see gazsi_launch_tokenize); this host copy survives
 * solely to warm the engine on startup literals. Keep the two in step: the
 * device kernel is a transliteration of this function, and
 * tests/test_gpu_pipeline.cu asserts they agree byte for byte.
 */

/*
 * tokenize_text - Convert text to token IDs and attention mask
 *
 * @text:           Input text
 * @input_ids:      Output token IDs (must be pre-allocated SEQUENCE_LENGTH)
 * @attention_mask: Output attention mask (must be pre-allocated SEQUENCE_LENGTH)
 *
 * Returns: Actual token count
 */
static int tokenize_text(const char* text,
                         int64_t* input_ids,
                         int64_t* attention_mask) {
    memset(input_ids, 0, SEQUENCE_LENGTH * sizeof(int64_t));
    memset(attention_mask, 0, SEQUENCE_LENGTH * sizeof(int64_t));

    input_ids[0] = 101;
    attention_mask[0] = 1;

    if (!text || text[0] == '\0') {
        input_ids[1] = 102;
        attention_mask[1] = 1;
        return 2;
    }

    int token_pos = 1;
    uint32_t hash = 0;
    bool in_word = false;

    for (const char *p = text; *p && token_pos < SEQUENCE_LENGTH - 1; p++) {
        if (*p == ' ') {
            if (in_word) {
                input_ids[token_pos] = 1000 + (hash % 20000);
                attention_mask[token_pos] = 1;
                token_pos++;
                hash = 0;
                in_word = false;
            }
        } else {
            hash = hash * 31 + (uint8_t)*p;
            in_word = true;
        }
    }

    if (in_word && token_pos < SEQUENCE_LENGTH - 1) {
        input_ids[token_pos] = 1000 + (hash % 20000);
        attention_mask[token_pos] = 1;
        token_pos++;
    }

    input_ids[token_pos] = 102;
    attention_mask[token_pos] = 1;
    token_pos++;

    return token_pos;
}

// Wrapper struct to hold all TensorRT objects
struct TensorRT_Context {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;  // Legacy single context
    std::vector<std::unique_ptr<nvinfer1::IExecutionContext>> contexts;  // Context Pool

    // Dynamic tensor names (detected from engine)
    std::string output_tensor_name;
    std::string pooler_tensor_name;
    std::string position_ids_name;
    bool has_token_type_ids;
    bool has_pooler_output;
    bool has_position_ids;
    bool output_has_seq_dim;
    bool output_is_next_token;
    int embedding_dim;

    // Official GPT-2 token decode metadata. Control data is loaded once on
    // the host, then kept on the GPU; request/result payload never uses it on
    // the CPU.
    uint32_t *d_decode_offsets;
    char *d_decode_bytes;
    uint32_t decode_vocab_size;
    uint32_t decode_bytes_size;

    ~TensorRT_Context() {
        if (d_decode_offsets != nullptr)
            cudaFree(d_decode_offsets);
        if (d_decode_bytes != nullptr)
            cudaFree(d_decode_bytes);
    }
};

struct GPT2DecodeHeader {
    char magic[8];
    uint32_t vocab_size;
    uint32_t bytes_size;
};

static bool load_gpt2_decode_table(TensorRT_Context *model) {
    const char *path = std::getenv("GAZSI_GPT2_DECODE_TABLE");
    if (path == nullptr || path[0] == '\0') {
        std::cerr << "[TensorRT] Error: next_token_id engine requires "
                  << "GAZSI_GPT2_DECODE_TABLE" << std::endl;
        return false;
    }

    std::ifstream file(path, std::ios::binary);
    if (!file.good()) {
        std::cerr << "[TensorRT] Error: cannot read GPT-2 decode table: "
                  << path << std::endl;
        return false;
    }

    GPT2DecodeHeader header = {};
    file.read(reinterpret_cast<char *>(&header), sizeof(header));
    static const char expected_magic[8] = {'G', 'Z', 'G', 'P', 'T', '2', 'D', '1'};
    if (!file || std::memcmp(header.magic, expected_magic, sizeof(expected_magic)) != 0 ||
        header.vocab_size != GAZSI_GPT2_VOCAB_SIZE || header.bytes_size == 0) {
        std::cerr << "[TensorRT] Error: invalid GPT-2 decode table header" << std::endl;
        return false;
    }

    std::vector<uint32_t> offsets((size_t)header.vocab_size + 1);
    std::vector<char> bytes(header.bytes_size);
    file.read(reinterpret_cast<char *>(offsets.data()),
              (std::streamsize)(offsets.size() * sizeof(uint32_t)));
    file.read(bytes.data(), (std::streamsize)bytes.size());
    if (!file || offsets.front() != 0 || offsets.back() != header.bytes_size) {
        std::cerr << "[TensorRT] Error: truncated GPT-2 decode table" << std::endl;
        return false;
    }
    for (size_t i = 1; i < offsets.size(); i++) {
        if (offsets[i] < offsets[i - 1] || offsets[i] > header.bytes_size) {
            std::cerr << "[TensorRT] Error: corrupt GPT-2 decode offsets" << std::endl;
            return false;
        }
    }

    if (cudaMalloc(reinterpret_cast<void **>(&model->d_decode_offsets),
                   offsets.size() * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void **>(&model->d_decode_bytes),
                   bytes.size()) != cudaSuccess) {
        std::cerr << "[TensorRT] Error: cannot allocate GPT-2 decode table on GPU"
                  << std::endl;
        return false;
    }
    if (cudaMemcpy(model->d_decode_offsets, offsets.data(),
                   offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(model->d_decode_bytes, bytes.data(), bytes.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        std::cerr << "[TensorRT] Error: cannot upload GPT-2 decode table" << std::endl;
        return false;
    }

    model->decode_vocab_size = header.vocab_size;
    model->decode_bytes_size = header.bytes_size;
    std::cout << "[TensorRT] GPT-2 decode table loaded on GPU (vocab="
              << header.vocab_size << ", bytes=" << header.bytes_size << ")"
              << std::endl;
    return true;
}

extern "C" TensorRT_Model_t* load_tensorrt_engine(const char* engine_path) {
    static Logger logger; /* TensorRT keeps a reference to it */
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.good()) {
        std::cerr << "Error: Could not read engine file: " << engine_path << std::endl;
        return nullptr;
    }

    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);

    std::vector<char> engine_blob(size);
    file.read(engine_blob.data(), size);
    file.close();

    auto model = new TensorRT_Context();
    model->d_decode_offsets = nullptr;
    model->d_decode_bytes = nullptr;
    model->decode_vocab_size = 0;
    model->decode_bytes_size = 0;
    model->runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!model->runtime) {
        std::cerr << "Error: Failed to create TensorRT Runtime." << std::endl;
        delete model;
        return nullptr;
    }

    model->engine.reset(model->runtime->deserializeCudaEngine(engine_blob.data(), size));
    if (!model->engine) {
        std::cerr << "Error: Failed to deserialize TensorRT Engine." << std::endl;
        delete model;
        return nullptr;
    }

    // Create legacy single context (backward compatibility)
    model->context.reset(model->engine->createExecutionContext());
    if (!model->context) {
        std::cerr << "Error: Failed to create TensorRT Execution Context." << std::endl;
        delete model;
        return nullptr;
    }

    // Detect tensor names from engine
    model->has_token_type_ids = false;
    model->has_pooler_output = false;
    model->has_position_ids = false;
    model->output_has_seq_dim = true;
    model->output_is_next_token = false;
    model->output_tensor_name = "output";
    model->pooler_tensor_name = "";
    model->position_ids_name = "";
    model->embedding_dim = 768;

    int num_tensors = model->engine->getNbIOTensors();
    std::cout << "[TensorRT] Detecting tensors from engine (" << num_tensors << " tensors):" << std::endl;

    for (int i = 0; i < num_tensors; i++) {
        const char* name = model->engine->getIOTensorName(i);
        auto mode = model->engine->getTensorIOMode(name);
        auto shape = model->engine->getTensorShape(name);

        std::cout << "  [" << i << "] " << name << " (";
        std::cout << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT") << "): shape=(";
        for (int d = 0; d < shape.nbDims; d++) {
            if (d > 0) std::cout << ", ";
            std::cout << shape.d[d];
        }
        std::cout << ")" << std::endl;

        // The tokenizer always writes SEQUENCE_LENGTH IDs per request
        if (strcmp(name, "input_ids") == 0 &&
            (shape.nbDims != 2 || shape.d[1] != SEQUENCE_LENGTH)) {
            std::cerr << "[TensorRT] Error: input_ids must have shape (batch, "
                      << SEQUENCE_LENGTH << "); this server cannot use the engine" << std::endl;
            delete model;
            return nullptr;
        }

        // Check for token_type_ids
        if (strcmp(name, "token_type_ids") == 0) {
            model->has_token_type_ids = true;
        }

        // Check for position_ids (LLaMA rotary embedding: scalar or 1D input)
        if (mode == nvinfer1::TensorIOMode::kINPUT &&
            strcmp(name, "input_ids") != 0 &&
            strcmp(name, "attention_mask") != 0 &&
            strcmp(name, "token_type_ids") != 0) {
            model->has_position_ids = true;
            model->position_ids_name = name;
        }

        // Check for output tensor name
        if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            if (strcmp(name, "next_token_id") == 0) {
                if (model->engine->getTensorDataType(name) != nvinfer1::DataType::kINT64) {
                    std::cerr << "[TensorRT] Error: next_token_id must be INT64" << std::endl;
                    delete model;
                    return nullptr;
                }
                model->output_tensor_name = "next_token_id";
                model->output_is_next_token = true;
                model->output_has_seq_dim = false;
                model->embedding_dim = 1;
            } else if (strcmp(name, "last_hidden_state") == 0) {
                model->output_tensor_name = "last_hidden_state";
            } else if (strcmp(name, "output") == 0) {
                model->output_tensor_name = "output";
            } else {
                // Secondary output (pooler output like "1895", "1001")
                model->has_pooler_output = true;
                model->pooler_tensor_name = name;
            }
            // Shape of the bound output only: BERT also lists pooler_output (batch, dim)
            const bool is_bound = (model->output_tensor_name == name);
            // Get output dim from shape (last dimension)
            if (is_bound && !model->output_is_next_token && shape.nbDims >= 2) {
                int dim = shape.d[shape.nbDims - 1];
                if (dim > 0) {
                    model->embedding_dim = dim;
                }
            }
            // Encoder: (batch, seq, dim) → 3D; Decoder: (batch, vocab) → 2D
            if (is_bound && !model->output_is_next_token)
                model->output_has_seq_dim = (shape.nbDims >= 3);
        }
    }

    std::cout << "[TensorRT] Model config: output_tensor=" << model->output_tensor_name
              << ", has_token_type_ids=" << (model->has_token_type_ids ? "yes" : "no")
              << ", has_pooler=" << (model->has_pooler_output ? model->pooler_tensor_name : "no")
              << ", has_position_ids=" << (model->has_position_ids ? model->position_ids_name : "no")
              << ", output_kind=" << (model->output_is_next_token ? "next_token_id" : "embedding")
              << ", embedding_dim=" << model->embedding_dim << std::endl;

    if (model->output_is_next_token && !load_gpt2_decode_table(model)) {
        delete model;
        return nullptr;
    }

    // Create Context Pool
    for (int i = 0; i < NUM_CONTEXTS; i++) {
        auto ctx = model->engine->createExecutionContext();
        if (!ctx) {
            std::cerr << "[CONTEXT_POOL] Error: Failed to create execution context " << i << std::endl;
            delete model;
            return nullptr;
        }
        model->contexts.emplace_back(ctx);
        std::cout << "[CONTEXT_POOL] Created context " << i << std::endl;
    }

    return model;
}


// Context Pool version - use specified context with dedicated buffers
extern "C" void simple_tokenize_and_infer_with_context(TensorRT_Model_t* model_ptr, int context_id,
                                                         const char* text, float* embeddings, int* token_count) {
    auto* model = static_cast<TensorRT_Context*>(model_ptr);

    // Validate parameters
    if (!model || !text || !embeddings || !token_count) {
        fprintf(stderr, "[CONTEXT_POOL] Error: Invalid parameters\n");
        if (token_count) *token_count = 0;
        return;
    }

    if (context_id < 0 || context_id >= NUM_CONTEXTS) {
        fprintf(stderr, "[CONTEXT_POOL] Error: Invalid context_id %d (must be 0-%d)\n", context_id, NUM_CONTEXTS-1);
        *token_count = 0;
        return;
    }

    if (model->contexts.empty() || !model->contexts[context_id]) {
        fprintf(stderr, "[CONTEXT_POOL] Error: Context %d not initialized\n", context_id);
        *token_count = 0;
        return;
    }

    try {
        // Use context pool's dedicated buffers (with pinned memory)
        auto& buffers = g_context_buffers[context_id];
        auto* context = model->contexts[context_id].get();

        // Tokenize directly into pinned memory
        *token_count = tokenize_text(text, buffers.h_input_ids, buffers.h_attention_mask);

        size_t input_size = SEQUENCE_LENGTH * sizeof(int64_t);
        int embed_dim = model->embedding_dim;
        size_t output_size = model->output_is_next_token
            ? sizeof(int64_t)
            : (size_t)embed_dim * sizeof(float);

        cudaStream_t stream = buffers.stream;

        // Async copy to GPU (pinned memory → device memory via DMA)
        CUDA_CHECK(cudaMemcpyAsync(buffers.d_input_ids, buffers.h_input_ids, input_size, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(buffers.d_attention_mask, buffers.h_attention_mask, input_size, cudaMemcpyHostToDevice, stream));

        // Set input shapes
        nvinfer1::Dims input_dims;
        input_dims.nbDims = 2;
        input_dims.d[0] = 1;  // batch size
        input_dims.d[1] = SEQUENCE_LENGTH;

        context->setInputShape("input_ids", input_dims);
        context->setInputShape("attention_mask", input_dims);
        if (model->has_token_type_ids) {
            context->setInputShape("token_type_ids", input_dims);
        }

        // Bind tensors
        context->setTensorAddress("input_ids", buffers.d_input_ids);
        context->setTensorAddress("attention_mask", buffers.d_attention_mask);
        if (model->has_token_type_ids) {
            context->setTensorAddress("token_type_ids", buffers.d_token_type_ids);
        }
        if (model->has_position_ids) {
            buffers.h_position_ids[0] = (int64_t)SEQUENCE_LENGTH;
            CUDA_CHECK(cudaMemcpyAsync(buffers.d_position_ids, buffers.h_position_ids,
                                        sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            context->setTensorAddress(model->position_ids_name.c_str(), buffers.d_position_ids);
        }
        context->setTensorAddress(model->output_tensor_name.c_str(), buffers.d_output);
        if (model->has_pooler_output && !model->pooler_tensor_name.empty()) {
            context->setTensorAddress(model->pooler_tensor_name.c_str(), buffers.d_pooler_output);
        }

        // Execute inference (async on same stream)
        context->enqueueV3(stream);

        // Async copy result back (device memory → pinned memory via DMA)
        CUDA_CHECK(cudaMemcpyAsync(buffers.h_output, buffers.d_output, output_size, cudaMemcpyDeviceToHost, stream));

        // Wait for all operations to complete
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Copy from pinned memory to user's buffer (fast memcpy)
        memcpy(embeddings, buffers.h_output, output_size);

    } catch (const std::exception& e) {
        fprintf(stderr, "[CONTEXT_POOL] Error in context %d: %s\n", context_id, e.what());
        *token_count = 0;
        for (int i = 0; i < model->embedding_dim; i++) {
            embeddings[i] = 0.0f;
        }
    }
}

/*
 * Device-Resident Batch Inference
 *
 * Combines N inferences into one batch, with tokenization and result
 * formatting executed by CUDA kernels on payload that never leaves device
 * memory. The host contributes exactly three things: kernel launches, the
 * TensorRT execution trigger, and a wall-clock reading.
 *
 * There are deliberately NO pinned host staging buffers for input ids,
 * attention mask or output embeddings here. Their absence is what guarantees
 * no request or result payload crosses PCIe. The one exception is h_staging,
 * which exists only while the GAZSI_HOST_STAGING ablation is switched on.
 */

#define MAX_BATCH_SIZE 8

struct BatchBuffers {
    // GPU device memory (batch_size × sequence_length)
    void *d_input_ids;
    void *d_attention_mask;
    void *d_token_type_ids;
    void *d_output;
    void *d_pooler_output;
    void *d_position_ids;

    // Token counts produced by the GPU tokenizer, consumed by the GPU formatter
    int32_t *d_token_counts;

    // Pinned host memory for position_ids only: a scalar control input
    // (sequence length), not request or result payload.
    int64_t *h_position_ids;

    // Ablation only: input ids, attention mask, then one output vector per request.
    // NULL unless host staging is enabled.
    char *h_staging;

    // Dedicated stream; both sets run the model on the same one
    cudaStream_t stream;

    // Overlap only: the model of this set has ended, its inputs are ready
    cudaEvent_t model_done, input_ready;
    uint64_t start_ns;
    int size;

    bool initialized;

    // CUDA Graph: pre-captured TensorRT execution per batch size.
    // Contains enqueueV3 only — no memcpy nodes, by design.
    cudaGraphExec_t graph_exec[MAX_BATCH_SIZE + 1];
    bool graphs_ready;
};

/*
 * The second set exists only with batch overlap: while the model runs on one, the
 * tokenizer fills the other. g_side_stream takes the short kernels next to the model.
 */
static BatchBuffers g_batch_buffers[2];
static int g_batch_sets = 1;
static cudaStream_t g_side_stream;

extern "C" void enable_batch_overlap(void) {
    g_batch_sets = 2;
}

static bool g_host_staging = false;
static uint64_t g_staged_requests = 0, g_staged_d2h_bytes = 0, g_staged_h2d_bytes = 0;

extern "C" void enable_host_staging(void) {
    g_host_staging = true;
}

extern "C" void get_host_staging_totals(uint64_t* requests, uint64_t* d2h_bytes, uint64_t* h2d_bytes) {
    *requests = g_staged_requests;
    *d2h_bytes = g_staged_d2h_bytes;
    *h2d_bytes = g_staged_h2d_bytes;
}

// One device -> pinned host -> device round trip, with the bytes accounted for.
static int stage_through_host(void *d_buf, size_t h_offset, size_t width, size_t pitch, int rows,
                              struct gazsi_stage_trace *trace) {
    if (gazsi_launch_host_round_trip(d_buf, g_batch_buffers[0].h_staging + h_offset, width, pitch,
                                     rows, g_batch_buffers[0].stream) != 0)
        return -1;
    g_staged_d2h_bytes += width * rows;
    g_staged_h2d_bytes += width * rows;
    if (trace && trace->cur) {
        trace->cur->staged_d2h_bytes += width * rows;
        trace->cur->staged_h2d_bytes += width * rows;
    }
    return 0;
}

// Initialize Batch Buffers (called once)
static void init_batch_set(BatchBuffers &set) {

    size_t input_size = MAX_BATCH_SIZE * SEQUENCE_LENGTH * sizeof(int64_t);
    size_t output_size = MAX_BATCH_SIZE * SEQUENCE_LENGTH * MAX_OUTPUT_DIM * sizeof(float);
    size_t pooler_size = MAX_BATCH_SIZE * MAX_OUTPUT_DIM * sizeof(float);

    // GPU buffers
    if (cudaMalloc(&set.d_input_ids, input_size) != cudaSuccess ||
        cudaMalloc(&set.d_attention_mask, input_size) != cudaSuccess ||
        cudaMalloc(&set.d_token_type_ids, input_size) != cudaSuccess ||
        cudaMalloc(&set.d_output, output_size) != cudaSuccess ||
        cudaMalloc(&set.d_pooler_output, pooler_size) != cudaSuccess ||
        cudaMalloc(&set.d_position_ids, sizeof(int64_t)) != cudaSuccess ||
        cudaMalloc(&set.d_token_counts, MAX_BATCH_SIZE * sizeof(int32_t)) != cudaSuccess) {
        fprintf(stderr, "[BATCH] Failed to allocate GPU buffers\n");
        return;
    }

    // Initialize token_type_ids to 0
    cudaMemset(set.d_token_type_ids, 0, input_size);
    cudaMemset(set.d_token_counts, 0, MAX_BATCH_SIZE * sizeof(int32_t));

    // Pinned host memory for the position_ids scalar only
    if (cudaHostAlloc(&set.h_position_ids, sizeof(int64_t), cudaHostAllocDefault) != cudaSuccess) {
        fprintf(stderr, "[BATCH] Failed to allocate pinned position_ids\n");
        return;
    }
    if (g_host_staging &&
        cudaHostAlloc(&set.h_staging,
                      2 * input_size + MAX_BATCH_SIZE * MAX_OUTPUT_DIM * sizeof(float),
                      cudaHostAllocDefault) != cudaSuccess) {
        fprintf(stderr, "[BATCH] Failed to allocate pinned staging buffer\n");
        return;
    }

    /*
     * GPUNetIO keeps long-running RX/TX kernels resident while serving.  Put
     * inference on the device's highest-priority stream so its short tokenizer
     * and TensorRT kernels are admitted ahead of the persistent dataplane work.
     * Lower numeric CUDA priorities are more important.
     */
    int least_priority = 0;
    int greatest_priority = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) != cudaSuccess) {
        fprintf(stderr, "[BATCH] Failed to query CUDA stream priority range\n");
        return;
    }
    if (&set != &g_batch_buffers[0]) {
        set.stream = g_batch_buffers[0].stream;
    } else if (cudaStreamCreateWithPriority(&set.stream,
                                     cudaStreamNonBlocking,
                                     greatest_priority) != cudaSuccess) {
        fprintf(stderr, "[BATCH] Failed to create stream\n");
        return;
    }

    if (g_batch_sets > 1 &&
        (cudaEventCreateWithFlags(&set.model_done, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&set.input_ready, cudaEventDisableTiming) != cudaSuccess ||
         (!g_side_stream && cudaStreamCreateWithPriority(&g_side_stream, cudaStreamNonBlocking,
                                                         greatest_priority) != cudaSuccess))) {
        fprintf(stderr, "[BATCH] Failed to create the overlap stream\n");
        return;
    }

    set.initialized = true;
    fprintf(stderr,
            "[BATCH] Device-resident batch buffers initialized (max_batch=%d, "
            "stream_priority=%d, range=%d..%d)\n",
            MAX_BATCH_SIZE, greatest_priority, greatest_priority, least_priority);
}

static void init_batch_buffers() {
    for (int i = 0; i < g_batch_sets; i++)
        if (!g_batch_buffers[i].initialized)
            init_batch_set(g_batch_buffers[i]);
}

// Bind engine tensors to the fixed device buffers for a given batch size.
// Shapes and addresses are CPU-side context state, so this is done outside
// any graph capture.
static bool bind_tensors(TensorRT_Context* model, nvinfer1::IExecutionContext* context, BatchBuffers &set, int bs) {
    nvinfer1::Dims input_dims;
    input_dims.nbDims = 2;
    input_dims.d[0] = bs;
    input_dims.d[1] = SEQUENCE_LENGTH;

    if (!context->setInputShape("input_ids", input_dims)) return false;
    if (!context->setInputShape("attention_mask", input_dims)) return false;
    if (model->has_token_type_ids) {
        if (!context->setInputShape("token_type_ids", input_dims)) return false;
    }

    context->setTensorAddress("input_ids", set.d_input_ids);
    context->setTensorAddress("attention_mask", set.d_attention_mask);
    if (model->has_token_type_ids) {
        context->setTensorAddress("token_type_ids", set.d_token_type_ids);
    }
    if (model->has_position_ids) {
        set.h_position_ids[0] = (int64_t)SEQUENCE_LENGTH;
        if (cudaMemcpy(set.d_position_ids, set.h_position_ids,
                       sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        context->setTensorAddress(model->position_ids_name.c_str(), set.d_position_ids);
    }
    context->setTensorAddress(model->output_tensor_name.c_str(), set.d_output);
    if (model->has_pooler_output && !model->pooler_tensor_name.empty()) {
        context->setTensorAddress(model->pooler_tensor_name.c_str(), set.d_pooler_output);
    }
    return true;
}

// Floats between consecutive batch elements in the output tensor.
static inline int output_stride(const TensorRT_Context* model) {
    return model->output_has_seq_dim
        ? SEQUENCE_LENGTH * model->embedding_dim
        : model->embedding_dim;
}

/*
 * CUDA Graph Capture for Device-Resident Batch Inference
 *
 * Captures TensorRT execution only, one graph per batch size. Input tensors
 * are filled in place by the tokenizer kernel and the output tensor is read in
 * place by the formatter kernel, both stream-ordered around the graph launch,
 * so the graph needs no memcpy nodes at all.
 *
 * Prerequisite: init_batch_buffers(). Buffer addresses are fixed at init time
 * and baked into each graph.
 */
static int capture_graphs(TensorRT_Context* model, BatchBuffers &set) {
    if (!set.initialized) {
        fprintf(stderr, "[CUDA_GRAPH] Error: batch buffers not initialized\n");
        return -1;
    }

    auto* context = model->contexts[0].get();
    cudaStream_t stream = set.stream;

    // Determine max batch from engine profile
    auto max_shape = model->engine->getProfileShape("input_ids", 0, nvinfer1::OptProfileSelector::kMAX);
    int engine_max_batch = (max_shape.nbDims >= 1 && max_shape.d[0] > 0) ? max_shape.d[0] : 1;
    int graph_max_batch = std::min(MAX_BATCH_SIZE, engine_max_batch);

    fprintf(stderr, "[CUDA_GRAPH] Engine max batch=%d, capturing device-resident graphs for bs 1-%d\n",
            engine_max_batch, graph_max_batch);

    for (int bs = 1; bs <= graph_max_batch; bs++) {
        if (!bind_tensors(model, context, set, bs)) {
            fprintf(stderr, "[CUDA_GRAPH] Error: tensor binding failed for bs=%d\n", bs);
            return -1;
        }

        // Warm-up run: let TensorRT initialize internal cuBLAS handles etc.
        if (!context->enqueueV3(stream)) {
            fprintf(stderr, "[CUDA_GRAPH] Error: warm-up enqueueV3 failed for bs=%d\n", bs);
            return -1;
        }
        cudaStreamSynchronize(stream);

        cudaGraph_t graph;
        cudaError_t err;

        err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        if (err != cudaSuccess) {
            fprintf(stderr, "[CUDA_GRAPH] Error: cudaStreamBeginCapture failed for bs=%d: %s\n",
                    bs, cudaGetErrorString(err));
            return -1;
        }

        // Inference only — inputs and outputs are already where they belong
        context->enqueueV3(stream);

        err = cudaStreamEndCapture(stream, &graph);
        if (err != cudaSuccess) {
            fprintf(stderr, "[CUDA_GRAPH] Error: cudaStreamEndCapture failed for bs=%d: %s\n",
                    bs, cudaGetErrorString(err));
            return -1;
        }

        err = cudaGraphInstantiate(&set.graph_exec[bs], graph, NULL, NULL, 0);
        cudaGraphDestroy(graph);  // Original graph no longer needed
        if (err != cudaSuccess) {
            fprintf(stderr, "[CUDA_GRAPH] Error: cudaGraphInstantiate failed for bs=%d: %s\n",
                    bs, cudaGetErrorString(err));
            return -1;
        }

        fprintf(stderr, "[CUDA_GRAPH] Captured inference-only graph for batch_size=%d\n", bs);
    }

    set.graphs_ready = true;
    fprintf(stderr, "[CUDA_GRAPH] All %d device-resident graphs captured successfully\n", graph_max_batch);
    return 0;
}

extern "C" int init_cuda_graphs_device_resident(TensorRT_Model_t* model_ptr) {
    auto* model = static_cast<TensorRT_Context*>(model_ptr);

    if (!model || model->contexts.empty() || !model->contexts[0]) {
        fprintf(stderr, "[CUDA_GRAPH] Error: model or context not ready\n");
        return -1;
    }

    init_batch_buffers();
    for (int i = 0; i < g_batch_sets; i++)
        if (capture_graphs(model, g_batch_buffers[i]) != 0)
            return -1;
    return 0;
}

static inline uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/*
 * The device-resident path has one hard requirement the old host path did not:
 * the tokenizer kernel reads the payload plane and writes the engine's input
 * tensors, so both must be reachable from one device. When payload staging went
 * through host memory a cross-device split merely ran slowly; now it would read
 * an address that is not mapped on the executing device.
 *
 * Checked once and reported loudly rather than left to corrupt silently.
 */
static bool check_same_device(const struct inference_payload_plane *plane) {
    static int verdict = -1;
    if (verdict >= 0)
        return verdict == 1;

    cudaPointerAttributes pa, ta;
    if (cudaPointerGetAttributes(&pa, (const void *)plane) != cudaSuccess ||
        cudaPointerGetAttributes(&ta, g_batch_buffers[0].d_input_ids) != cudaSuccess) {
        fprintf(stderr, "[BATCH] Error: cannot query device residency of payload/tensors\n");
        verdict = 0;
        return false;
    }

    if (pa.device != ta.device) {
        fprintf(stderr,
                "[BATCH] FATAL: payload plane is on CUDA device %d but TensorRT input "
                "tensors are on device %d. The device-resident path needs both on one "
                "device; run DOCA and TensorRT on the same GPU.\n",
                pa.device, ta.device);
        verdict = 0;
        return false;
    }

    fprintf(stderr, "[BATCH] Payload plane and TensorRT tensors both on CUDA device %d\n",
            pa.device);
    verdict = 1;
    return true;
}

static bool graph_replay_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *disable_graph = std::getenv("GAZSI_DISABLE_CUDA_GRAPH");
        enabled = !(disable_graph != nullptr &&
                    disable_graph[0] != '\0' &&
                    std::strcmp(disable_graph, "0") != 0);
        fprintf(stderr, "[BATCH] CUDA Graph replay %s\n",
                enabled ? "enabled" : "disabled; using enqueueV3");
    }
    return enabled;
}

/* Overlap needs a graph per set: enqueueV3 would rebind the tensors of a running model */
extern "C" int batch_overlap_ready(void) {
    return g_batch_sets > 1 && graph_replay_enabled() &&
           g_batch_buffers[0].graphs_ready && g_batch_buffers[1].graphs_ready;
}

/* First half of a batch: tokenizer and model. behind: another model run is still going on. */
extern "C" int batch_submit_device_resident(TensorRT_Model_t* model_ptr,
                                            struct inference_payload_plane* plane,
                                            const struct gazsi_batch_item* d_items,
                                            int batch_size, int set_index, int behind,
                                            struct gazsi_stage_trace* trace) {
    auto* model = static_cast<TensorRT_Context*>(model_ptr);

    /*
     * A null plane/ring/model is a wiring mistake, not a bad request: it is
     * identical on every subsequent batch, so it is fatal. Only batch_size is
     * per-batch data and therefore recoverable.
     */
    if (!model || !plane || !d_items) {
        fprintf(stderr, "[BATCH] FATAL: Invalid parameters\n");
        return GAZSI_INFER_ERR_FATAL;
    }
    if (batch_size < 1 || batch_size > MAX_BATCH_SIZE) {
        fprintf(stderr, "[BATCH] Error: Invalid batch_size %d (must be 1-%d)\n", batch_size, MAX_BATCH_SIZE);
        return GAZSI_INFER_ERR_BATCH;
    }

    init_batch_buffers();
    if (!g_batch_buffers[set_index].initialized) {
        fprintf(stderr, "[BATCH] FATAL: Batch buffers not initialized (CUDA allocation)\n");
        return GAZSI_INFER_ERR_FATAL;
    }
    if (model->contexts.empty() || !model->contexts[0]) {
        fprintf(stderr, "[BATCH] FATAL: Context 0 not available\n");
        return GAZSI_INFER_ERR_FATAL;
    }
    if (!check_same_device(plane))
        return GAZSI_INFER_ERR_FATAL;

    try {
        auto* context = model->contexts[0].get();
        BatchBuffers &set = g_batch_buffers[set_index];
        cudaStream_t stream = set.stream;

        gazsi_stage_cpu(trace, GAZSI_CPU_SUBMIT);
        gazsi_stage_gpu(trace, GAZSI_GPU_BEGIN, stream);

        set.start_ns = monotonic_ns();
        set.size = batch_size;

        /* 1. Tokenize device-resident request bytes straight into the engine inputs */
        if (gazsi_launch_tokenize(plane, d_items, batch_size,
                                  set.d_input_ids,
                                  set.d_attention_mask,
                                  set.d_token_counts,
                                  SEQUENCE_LENGTH, behind ? g_side_stream : stream) != 0) {
            fprintf(stderr, "[BATCH] FATAL: tokenizer launch failed\n");
            return GAZSI_INFER_ERR_FATAL;
        }
        gazsi_stage_gpu(trace, GAZSI_GPU_INPUT_READY, stream);
        if (behind) {
            CUDA_CHECK(cudaEventRecord(set.input_ready, g_side_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, set.input_ready, 0));
        }

        if (g_host_staging) {
            const size_t in_bytes = (size_t)batch_size * SEQUENCE_LENGTH * sizeof(int64_t);
            if (stage_through_host(set.d_input_ids, 0,
                                   in_bytes, in_bytes, 1, trace) != 0 ||
                stage_through_host(set.d_attention_mask, in_bytes,
                                   in_bytes, in_bytes, 1, trace) != 0)
                return GAZSI_INFER_ERR_FATAL;
            g_staged_requests += batch_size;
        }

        /*
         * 2. Trigger TensorRT execution.
         *
         * This host call is the one unavoidable control-plane crossing:
         * TensorRT has no device-side execution API, so a persistent GPU
         * kernel cannot start an inference. Only the trigger is on the host —
         * every tensor involved stays in device memory.
         */
        gazsi_stage_gpu(trace, GAZSI_GPU_MODEL_BEGIN, stream);
        gazsi_stage_cpu(trace, GAZSI_CPU_MODEL_CALL);

        if (graph_replay_enabled() && set.graphs_ready &&
            set.graph_exec[batch_size]) {
            CUDA_CHECK(cudaGraphLaunch(set.graph_exec[batch_size], stream));
        } else {
            if (!bind_tensors(model, context, set, batch_size)) {
                fprintf(stderr, "[BATCH] FATAL: tensor binding failed\n");
                return GAZSI_INFER_ERR_FATAL;
            }
            if (!context->enqueueV3(stream)) {
                fprintf(stderr, "[BATCH] FATAL: enqueueV3 failed\n");
                return GAZSI_INFER_ERR_FATAL;
            }
        }
        gazsi_stage_cpu(trace, GAZSI_CPU_MODEL_RETURN);
        gazsi_stage_gpu(trace, GAZSI_GPU_MODEL_END, stream);
        if (g_batch_sets > 1)
            CUDA_CHECK(cudaEventRecord(set.model_done, stream));
        return GAZSI_INFER_OK;

    } catch (const std::exception& e) {
        /*
         * The only throw sites reachable from here are CUDA_CHECK (graph
         * launch, stream sync) and TensorRT itself. Both leave the context in
         * a state the next batch cannot recover from.
         */
        fprintf(stderr, "[BATCH] FATAL: Exception: %s\n", e.what());
        return GAZSI_INFER_ERR_FATAL;
    }
}

/*
 * Wait for the model without keeping a core busy: sleep until shortly before the time the
 * last batch of this size took, then spin. The sleep comes in steps, so a batch that ends
 * early is noticed one step late at most.
 */
#define SPIN_BEFORE_END_NS 300000
#define SLEEP_STEP_US 100
static bool g_spin_wait = false;
static uint64_t g_model_ns[MAX_BATCH_SIZE + 1]; /* last batch of each size, 0 = none yet */

extern "C" void enable_spin_wait(void) {
    g_spin_wait = true;
}

static bool model_end_is_far(const BatchBuffers &set) {
    return !g_spin_wait &&
           monotonic_ns() - set.start_ns + SLEEP_STEP_US * 1000 + SPIN_BEFORE_END_NS < g_model_ns[set.size];
}

extern "C" void batch_model_pause(int set_index) {
    if (model_end_is_far(g_batch_buffers[set_index]))
        usleep(SLEEP_STEP_US);
    else
        __asm__ __volatile__("pause" ::: "memory");
}

/* 1 = the model of this batch has ended, 0 = it runs, -1 = CUDA failed */
extern "C" int batch_model_done(int set_index) {
    cudaError_t err = cudaEventQuery(g_batch_buffers[set_index].model_done);
    return err == cudaSuccess ? 1 : err == cudaErrorNotReady ? 0 : -1;
}

/* Second half: responses. followed: the next batch is already queued behind this one. */
extern "C" int batch_finish_device_resident(TensorRT_Model_t* model_ptr,
                                            struct inference_ring_buffer* ring,
                                            struct inference_payload_plane* plane,
                                            const struct gazsi_batch_item* d_items,
                                            int batch_size, int set_index, int followed,
                                            long* out_elapsed_us,
                                            struct gazsi_stage_trace* trace) {
    auto* model = static_cast<TensorRT_Context*>(model_ptr);

    if (!model || !ring || !plane || !d_items || !out_elapsed_us) {
        fprintf(stderr, "[BATCH] FATAL: Invalid parameters\n");
        return GAZSI_INFER_ERR_FATAL;
    }

    try {
        BatchBuffers &set = g_batch_buffers[set_index];
        cudaStream_t stream = set.stream;

        /*
         * 3. Sync: makes the output tensor visible device-wide before the
         *    formatter reads it, and pins down the inference time that goes
         *    into the response body.
         */
        if (followed) {
            CUDA_CHECK(cudaEventSynchronize(set.model_done));
        } else {
            while (model_end_is_far(set) && cudaStreamQuery(stream) == cudaErrorNotReady)
                usleep(SLEEP_STEP_US);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        uint64_t now_ns = monotonic_ns();
        g_model_ns[batch_size] = now_ns - set.start_ns;
        long elapsed_us = (long)((now_ns - set.start_ns) / 1000ULL);
        if (followed) {
            /* The next batch has the model from here on; the rest goes next to it */
            g_batch_buffers[1 - set_index].start_ns = now_ns;
            stream = g_side_stream;
        }
        gazsi_stage_cpu(trace, GAZSI_CPU_MODEL_SYNC);
        /* No model runs: TX may start now, to be there when the responses are written */
        if (!followed)
            __atomic_store_n(&ring->batch_running, 0, __ATOMIC_RELEASE);

        if (g_host_staging) {
            /* One vector per request, as the host-path baseline moves, or one token id */
            const size_t width = model->output_is_next_token
                ? sizeof(int64_t) : model->embedding_dim * sizeof(float);
            const size_t pitch = model->output_is_next_token
                ? sizeof(int64_t) : output_stride(model) * sizeof(float);
            if (width > MAX_OUTPUT_DIM * sizeof(float) ||
                stage_through_host(set.d_output,
                                   2 * (size_t)MAX_BATCH_SIZE * SEQUENCE_LENGTH * sizeof(int64_t),
                                   width, pitch, batch_size, trace) != 0)
                return GAZSI_INFER_ERR_FATAL;
        }
        gazsi_stage_gpu(trace, GAZSI_GPU_FORMAT_BEGIN, stream);

        /* 4. Format the response bytes in place, in device memory */
        int format_rc;
        if (model->output_is_next_token) {
            format_rc = gazsi_launch_format_next_tokens(
                ring, plane, d_items, batch_size,
                (const int64_t *)set.d_output,
                set.d_token_counts,
                model->d_decode_offsets, model->decode_vocab_size,
                model->d_decode_bytes, model->decode_bytes_size,
                elapsed_us, stream);
        } else {
            format_rc = gazsi_launch_format_results(
                ring, plane, d_items, batch_size,
                (const float *)set.d_output,
                set.d_token_counts,
                model->embedding_dim, output_stride(model),
                elapsed_us, stream);
        }
        if (format_rc != 0) {
            fprintf(stderr, "[BATCH] FATAL: result formatter launch failed\n");
            return GAZSI_INFER_ERR_FATAL;
        }
        gazsi_stage_gpu(trace, GAZSI_GPU_FORMAT_END, stream);

        /*
         * 5. Sync before returning. The caller publishes RESULT_READY next,
         *    and the response bytes must be visible device-wide before the TX
         *    kernel can observe that state change.
         */
        CUDA_CHECK(cudaStreamSynchronize(stream));
        gazsi_stage_cpu(trace, GAZSI_CPU_FORMAT_SYNC);

        *out_elapsed_us = elapsed_us;
        return GAZSI_INFER_OK;

    } catch (const std::exception& e) {
        /*
         * The only throw sites reachable from here are CUDA_CHECK (graph
         * launch, stream sync) and TensorRT itself. Both leave the context in
         * a state the next batch cannot recover from.
         */
        fprintf(stderr, "[BATCH] FATAL: Exception: %s\n", e.what());
        return GAZSI_INFER_ERR_FATAL;
    }
}

extern "C" int batch_infer_device_resident(TensorRT_Model_t* model_ptr,
                                           struct inference_ring_buffer* ring,
                                           struct inference_payload_plane* plane,
                                           const struct gazsi_batch_item* d_items,
                                           int batch_size,
                                           long* out_elapsed_us,
                                           struct gazsi_stage_trace* trace) {
    int rc = batch_submit_device_resident(model_ptr, plane, d_items, batch_size, 0, 0, trace);

    return rc != GAZSI_INFER_OK ? rc
        : batch_finish_device_resident(model_ptr, ring, plane, d_items, batch_size, 0, 0,
                                       out_elapsed_us, trace);
}
