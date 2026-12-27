/*
 * Host service for the GAZSI evaluation.
 * The CPU handles HTTP input and output. The GPU runs TensorRT.
 * See README.md at the project root for the build and run settings.
 */

















#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <memory>
#include <thread>
#include <atomic>
#include <algorithm>
#include <deque>

#include <unistd.h>
#include <sys/socket.h>
#include <sys/epoll.h>
#include <sys/prctl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <signal.h>

#include "NvInfer.h"
#include <cuda_runtime_api.h>

/* ─── Constants (match GAZSI) ─── */
#ifndef SEQUENCE_LENGTH
#define SEQUENCE_LENGTH 128
#endif
#define MAX_OUTPUT_DIM 32768
#define MAX_EVENTS 512
#define RECV_BUF_SIZE 4096

static std::atomic<bool> g_quit{false};

/* ─── TensorRT Logger ─── */
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            fprintf(stderr, "[TRT] %s\n", msg);
    }
};

/* ─── Model Context ─── */
struct ModelContext {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;

    std::string output_tensor_name;
    std::string pooler_tensor_name;
    std::string position_ids_name;
    bool has_token_type_ids = false;
    bool has_pooler_output = false;
    bool has_position_ids = false;
    bool output_is_next_token = false;
    int embedding_dim = 768;
    int max_batch = 0;         /* 0 = original one-request-at-a-time path */
    size_t output_bytes = 0;   /* bytes one request needs from the bound output */
    size_t output_stride = 0;  /* bytes between consecutive requests in it */

    /* GPU buffers */
    void *d_input_ids = nullptr;
    void *d_attention_mask = nullptr;
    void *d_token_type_ids = nullptr;
    void *d_output = nullptr;
    void *d_pooler_output = nullptr;
    void *d_position_ids = nullptr;

    /* Pinned host buffers */
    int64_t *h_input_ids = nullptr;
    int64_t *h_attention_mask = nullptr;
    float *h_output = nullptr;
    int64_t h_position_ids = 0;

    cudaStream_t stream = nullptr;

    /* The buffers a batch graph is captured with */
    struct Buffers { void *d_ids, *d_mask, *d_out; int64_t *h_ids, *h_mask; float *h_out; };
    Buffers buffers() const { return {d_input_ids, d_attention_mask, d_output, h_input_ids, h_attention_mask, h_output}; }
    void set_buffers(const Buffers& b) {
        d_input_ids = b.d_ids; d_attention_mask = b.d_mask; d_output = b.d_out;
        h_input_ids = b.h_ids; h_attention_mask = b.h_mask; h_output = b.h_out;
    }
};

/* ─── Tokenizer (identical to GAZSI tensorrt.cu) ─── */
static int tokenize_text(const char* text, int64_t* input_ids, int64_t* attention_mask) {
    memset(input_ids, 0, SEQUENCE_LENGTH * sizeof(int64_t));
    memset(attention_mask, 0, SEQUENCE_LENGTH * sizeof(int64_t));

    input_ids[0] = 101;      /* [CLS] */
    attention_mask[0] = 1;

    if (!text || text[0] == '\0') {
        input_ids[1] = 102;  /* [SEP] */
        attention_mask[1] = 1;
        return 2;
    }

    std::istringstream iss(text);
    std::string word;
    int pos = 1;
    int count = 1;

    while (std::getline(iss, word, ' ') && pos < SEQUENCE_LENGTH - 1) {
        if (!word.empty()) {
            uint32_t hash = 0;
            for (char c : word)
                hash = hash * 31 + (uint8_t)c;
            input_ids[pos] = 1000 + (hash % 20000);
            attention_mask[pos] = 1;
            pos++;
            count++;
        }
    }

    if (pos < SEQUENCE_LENGTH) {
        input_ids[pos] = 102;  /* [SEP] */
        attention_mask[pos] = 1;
        count++;
    }
    return count;
}

/* ─── URL decode (identical to GAZSI main.c) ─── */
static void url_decode(char *str) {
    char *src = str, *dst = str;
    while (*src) {
        if (*src == '%' && isxdigit((unsigned char)src[1]) && isxdigit((unsigned char)src[2])) {
            char hex[3] = {src[1], src[2], '\0'};
            *dst++ = (char)strtol(hex, NULL, 16);
            src += 3;
        } else if (*src == '+') {
            *dst++ = ' ';
            src++;
        } else {
            *dst++ = *src++;
        }
    }
    *dst = '\0';
}

/* A text cut at a length limit may end inside a UTF-8 character; drop that part */
static void drop_partial_utf8(char* text) {
    size_t len = strlen(text), start = len;
    while (start > 0 && len - start < 3 && ((unsigned char)text[start - 1] & 0xC0) == 0x80) start--;
    if (start == 0) return;
    unsigned char lead = text[--start];
    size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (len - start < need) text[start] = '\0';
}

/* ─── Load TRT Engine ─── */
/* A dynamic length (-1) is left to setInputShape, which knows the allowed range */
static bool input_length_matches(const nvinfer1::Dims& shape) {
    return shape.nbDims == 2 && (shape.d[1] == SEQUENCE_LENGTH || shape.d[1] < 0);
}

static ModelContext* load_engine(const char* path, int max_batch) {
    std::ifstream file(path, std::ios::binary);
    if (!file.good()) {
        fprintf(stderr, "Cannot read engine: %s\n", path);
        return nullptr;
    }

    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);
    std::vector<char> blob(size);
    file.read(blob.data(), size);
    file.close();

    auto* m = new ModelContext();
    m->max_batch = max_batch;
    static Logger logger;  /* the runtime keeps a reference past this call */

    m->runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!m->runtime) { delete m; return nullptr; }

    m->engine.reset(m->runtime->deserializeCudaEngine(blob.data(), size));
    if (!m->engine) { delete m; return nullptr; }

    m->context.reset(m->engine->createExecutionContext());
    if (!m->context) { delete m; return nullptr; }

    /* Detect tensor layout */
    m->output_tensor_name = "output";
    int n = m->engine->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char* name = m->engine->getIOTensorName(i);
        auto mode = m->engine->getTensorIOMode(name);
        auto shape = m->engine->getTensorShape(name);

        if (strcmp(name, "token_type_ids") == 0) m->has_token_type_ids = true;

        if (mode == nvinfer1::TensorIOMode::kINPUT &&
            strcmp(name, "input_ids") != 0 &&
            strcmp(name, "attention_mask") != 0 &&
            strcmp(name, "token_type_ids") != 0) {
            m->has_position_ids = true;
            m->position_ids_name = name;
        }

        if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            bool bound = true;
            if (strcmp(name, "last_hidden_state") == 0) m->output_tensor_name = "last_hidden_state";
            else if (strcmp(name, "output") == 0) m->output_tensor_name = "output";
            else if (strcmp(name, "next_token_id") == 0) {
                m->output_tensor_name = "next_token_id";
                m->output_is_next_token = true;
            }
            else { bound = false; m->has_pooler_output = true; m->pooler_tensor_name = name; }

            /*
             * Take the layout from the bound output only. BERT lists
             * pooler_output [B,768] after last_hidden_state [B,128,768], so
             * letting the last output win gives a stride 128 times too small.
             */
            if (bound) {
                m->output_bytes = m->output_is_next_token
                    ? sizeof(int64_t) : shape.d[shape.nbDims - 1] * sizeof(float);
                m->output_stride = m->output_bytes * (shape.nbDims >= 3 ? SEQUENCE_LENGTH : 1);
            }

            if (shape.nbDims >= 2 && shape.d[shape.nbDims - 1] > 0)
                m->embedding_dim = shape.d[shape.nbDims - 1];
        }
    }

    auto input_shape = m->engine->getTensorShape("input_ids");
    if (!input_length_matches(input_shape)) {
        fprintf(stderr, "Engine input length %ld does not match this build (%d)\n",
                input_shape.nbDims == 2 ? (long)input_shape.d[1] : -1L, SEQUENCE_LENGTH);
        delete m;
        return nullptr;
    }

    fprintf(stderr, "[Engine] %s: output=%s, embed_dim=%d, token_type_ids=%s, position_ids=%s\n",
            path, m->output_tensor_name.c_str(), m->embedding_dim,
            m->has_token_type_ids ? "yes" : "no",
            m->has_position_ids ? m->position_ids_name.c_str() : "no");

    /* Allocate GPU buffers */
    size_t rows = std::max(1, max_batch);
    size_t in_sz = rows * SEQUENCE_LENGTH * sizeof(int64_t);
    size_t out_sz = rows * SEQUENCE_LENGTH * MAX_OUTPUT_DIM * sizeof(float);
    size_t pooler_sz = rows * MAX_OUTPUT_DIM * sizeof(float);

    cudaMalloc(&m->d_input_ids, in_sz);
    cudaMalloc(&m->d_attention_mask, in_sz);
    cudaMalloc(&m->d_token_type_ids, in_sz);
    cudaMalloc(&m->d_output, out_sz);
    cudaMalloc(&m->d_pooler_output, pooler_sz);
    cudaMalloc(&m->d_position_ids, sizeof(int64_t));
    cudaMemset(m->d_token_type_ids, 0, in_sz);

    cudaHostAlloc((void**)&m->h_input_ids, in_sz, cudaHostAllocDefault);
    cudaHostAlloc((void**)&m->h_attention_mask, in_sz, cudaHostAllocDefault);
    cudaHostAlloc((void**)&m->h_output, rows * std::max(m->output_bytes, m->embedding_dim * sizeof(float)), cudaHostAllocDefault);

    cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking);

    return m;
}

/* ─── Run Inference ─── */
/* Stop on a rejected shape: the reply would not belong to the request */
static void set_input_shape(ModelContext* m, const nvinfer1::Dims& dims) {
    if (m->context->setInputShape("input_ids", dims) &&
        m->context->setInputShape("attention_mask", dims) &&
        (!m->has_token_type_ids || m->context->setInputShape("token_type_ids", dims)))
        return;
    fprintf(stderr, "Engine rejects input shape [%ld, %ld]\n", (long)dims.d[0], (long)dims.d[1]);
    exit(1);
}

static uint64_t ts_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static struct {
    uint64_t sum_tokenize, sum_h2d, sum_infer, sum_d2h;
    uint64_t count;
} g_prof = {};

static struct {
    uint64_t requests, h2d_bytes, d2h_bytes;
} g_copy_bytes = {};

static void run_inference(ModelContext* m, const char* text,
                          float* emb_out, int* token_count, long* elapsed_us) {
    uint64_t p0 = ts_ns();

    *token_count = tokenize_text(text, m->h_input_ids, m->h_attention_mask);

    uint64_t p1 = ts_ns();

    size_t in_sz = SEQUENCE_LENGTH * sizeof(int64_t);
    int edim = m->embedding_dim;
    size_t out_sz = edim * sizeof(float);

    g_copy_bytes.requests++;
    g_copy_bytes.h2d_bytes += 2 * in_sz;
    if (m->has_position_ids) g_copy_bytes.h2d_bytes += sizeof(int64_t);
    g_copy_bytes.d2h_bytes += out_sz;

    cudaMemcpyAsync(m->d_input_ids, m->h_input_ids, in_sz, cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_attention_mask, m->h_attention_mask, in_sz, cudaMemcpyHostToDevice, m->stream);
    cudaStreamSynchronize(m->stream);

    uint64_t p2 = ts_ns();

    nvinfer1::Dims dims;
    dims.nbDims = 2;
    dims.d[0] = 1;
    dims.d[1] = SEQUENCE_LENGTH;

    set_input_shape(m, dims);

    m->context->setTensorAddress("input_ids", m->d_input_ids);
    m->context->setTensorAddress("attention_mask", m->d_attention_mask);
    if (m->has_token_type_ids) m->context->setTensorAddress("token_type_ids", m->d_token_type_ids);
    if (m->has_position_ids) {
        m->h_position_ids = (int64_t)SEQUENCE_LENGTH;
        cudaMemcpyAsync(m->d_position_ids, &m->h_position_ids,
                        sizeof(int64_t), cudaMemcpyHostToDevice, m->stream);
        m->context->setTensorAddress(m->position_ids_name.c_str(), m->d_position_ids);
    }
    m->context->setTensorAddress(m->output_tensor_name.c_str(), m->d_output);
    if (m->has_pooler_output && !m->pooler_tensor_name.empty())
        m->context->setTensorAddress(m->pooler_tensor_name.c_str(), m->d_pooler_output);

    m->context->enqueueV3(m->stream);
    cudaStreamSynchronize(m->stream);

    uint64_t p3 = ts_ns();

    cudaMemcpyAsync(m->h_output, m->d_output, out_sz, cudaMemcpyDeviceToHost, m->stream);
    cudaStreamSynchronize(m->stream);

    uint64_t p4 = ts_ns();

    *elapsed_us = (long)((p4 - p0) / 1000);

    g_prof.sum_tokenize += (p1 - p0);
    g_prof.sum_h2d += (p2 - p1);
    g_prof.sum_infer += (p3 - p2);
    g_prof.sum_d2h += (p4 - p3);
    g_prof.count++;
    if (g_prof.count > 0 && g_prof.count % 1000 == 0) {
        fprintf(stderr, "[PROFILE] n=%lu tok=%.1fµs h2d=%.1fµs infer=%.1fµs d2h=%.1fµs total=%.1fµs\n",
            (unsigned long)g_prof.count,
            (double)g_prof.sum_tokenize / g_prof.count / 1000.0,
            (double)g_prof.sum_h2d / g_prof.count / 1000.0,
            (double)g_prof.sum_infer / g_prof.count / 1000.0,
            (double)g_prof.sum_d2h / g_prof.count / 1000.0,
            (double)(g_prof.sum_tokenize + g_prof.sum_h2d + g_prof.sum_infer + g_prof.sum_d2h) / g_prof.count / 1000.0);
    }

    memcpy(emb_out, m->h_output, (edim < 3 ? edim : 3) * sizeof(float));
}

/* ─── Optimized inference: CUDA Graph captures H2D + inference + D2H ─── */
static bool g_graph_ready = false;
static cudaGraphExec_t g_graph_exec = nullptr;

static void init_cuda_graph(ModelContext* m) {
    size_t in_sz = SEQUENCE_LENGTH * sizeof(int64_t);
    int edim = m->embedding_dim;
    size_t out_sz = edim * sizeof(float);

    nvinfer1::Dims dims;
    dims.nbDims = 2; dims.d[0] = 1; dims.d[1] = SEQUENCE_LENGTH;

    set_input_shape(m, dims);
    m->context->setTensorAddress("input_ids", m->d_input_ids);
    m->context->setTensorAddress("attention_mask", m->d_attention_mask);
    if (m->has_token_type_ids)
        m->context->setTensorAddress("token_type_ids", m->d_token_type_ids);
    if (m->has_position_ids) {
        m->h_position_ids = (int64_t)SEQUENCE_LENGTH;
        cudaMemcpy(m->d_position_ids, &m->h_position_ids,
                   sizeof(int64_t), cudaMemcpyHostToDevice);
        m->context->setTensorAddress(m->position_ids_name.c_str(), m->d_position_ids);
    }
    m->context->setTensorAddress(m->output_tensor_name.c_str(), m->d_output);
    if (m->has_pooler_output && !m->pooler_tensor_name.empty())
        m->context->setTensorAddress(m->pooler_tensor_name.c_str(), m->d_pooler_output);

    m->context->enqueueV3(m->stream);
    cudaStreamSynchronize(m->stream);

    cudaGraph_t graph;
    cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeGlobal);
    cudaMemcpyAsync(m->d_input_ids, m->h_input_ids, in_sz, cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_attention_mask, m->h_attention_mask, in_sz, cudaMemcpyHostToDevice, m->stream);
    m->context->enqueueV3(m->stream);
    cudaMemcpyAsync(m->h_output, m->d_output, out_sz, cudaMemcpyDeviceToHost, m->stream);
    cudaStreamEndCapture(m->stream, &graph);
    cudaGraphInstantiate(&g_graph_exec, graph, 0);
    cudaGraphDestroy(graph);
    g_graph_ready = true;
    fprintf(stderr, "[OPT] CUDA Graph captured for batch=1\n");
}

static void run_inference_optimized(ModelContext* m, const char* text,
                                     float* emb_out, int* token_count, long* elapsed_us) {
    uint64_t p0 = ts_ns();

    *token_count = tokenize_text(text, m->h_input_ids, m->h_attention_mask);

    uint64_t p1 = ts_ns();

    size_t in_sz = SEQUENCE_LENGTH * sizeof(int64_t);
    size_t out_sz = m->embedding_dim * sizeof(float);
    g_copy_bytes.requests++;
    g_copy_bytes.h2d_bytes += 2 * in_sz;
    g_copy_bytes.d2h_bytes += out_sz;

    cudaGraphLaunch(g_graph_exec, m->stream);
    cudaStreamSynchronize(m->stream);

    uint64_t p2 = ts_ns();

    *elapsed_us = (long)((p2 - p0) / 1000);

    g_prof.sum_tokenize += (p1 - p0);
    g_prof.sum_h2d += 0;
    g_prof.sum_infer += (p2 - p1);
    g_prof.sum_d2h += 0;
    g_prof.count++;
    if (g_prof.count > 0 && g_prof.count % 1000 == 0) {
        fprintf(stderr, "[PROFILE-OPT] n=%lu tok=%.1fµs graph=%.1fµs total=%.1fµs\n",
            (unsigned long)g_prof.count,
            (double)g_prof.sum_tokenize / g_prof.count / 1000.0,
            (double)g_prof.sum_infer / g_prof.count / 1000.0,
            (double)(g_prof.sum_tokenize + g_prof.sum_infer) / g_prof.count / 1000.0);
    }

    int edim = m->embedding_dim;
    memcpy(emb_out, m->h_output, (edim < 3 ? edim : 3) * sizeof(float));
}

static bool g_optimized = false;

/* ─── Set socket non-blocking ─── */
static int set_nonblocking(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

/* ─── Parse "GET /inference?d=... HTTP/1.1" → extract d value ─── */
static bool parse_request(const char* buf, int len, char* data_out, int data_max) {
    /* Find "GET /inference?d=" */
    const char* p = strstr(buf, "GET /inference?d=");
    if (!p) {
        /* Also handle /health */
        if (strstr(buf, "GET /health")) {
            data_out[0] = '\0';
            return true;  /* signal health check via empty string, caller checks path */
        }
        return false;
    }

    p += strlen("GET /inference?d=");
    const char* end = strchr(p, ' ');
    if (!end) end = strchr(p, '\r');
    if (!end) end = buf + len;

    int copy_len = (int)(end - p);
    bool cut = copy_len >= data_max;
    if (cut) {
        copy_len = data_max - 1;
        const char* next = p + copy_len;   /* first byte left out; never stop inside %XX */
        if (next[-1] == '%' && isxdigit((unsigned char)next[0]) && isxdigit((unsigned char)next[1]))
            copy_len -= 1;
        else if (next[-2] == '%' && isxdigit((unsigned char)next[-1]) && isxdigit((unsigned char)next[0]))
            copy_len -= 2;
    }
    memcpy(data_out, p, copy_len);
    data_out[copy_len] = '\0';

    url_decode(data_out);
    if (cut) drop_partial_utf8(data_out);
    return true;
}

/* ─── Response ─── */
/* Holds the longest input (1023 bytes) with every byte escaped as \u00xx, plus the other fields */
#define RESPONSE_BODY_MAX 8192

/* Same rules as GAZSI: \" and \\, control bytes as \u00xx, every other byte copied */
static std::string json_escape(const char* text) {
    std::string out;
    for (; *text; text++) {
        if ((unsigned char)*text < 0x20) {
            char code[16];
            snprintf(code, sizeof(code), "\\u%04x", *text);
            out += code;
            continue;
        }
        if (*text == '"' || *text == '\\') out += '\\';
        out += *text;
    }
    return out;
}

/* result holds the model-specific fields. A body that does not fit is an error, never a cut reply. */
static void send_result(int fd, const char* input, int tokens, const char* result, long elapsed_us, int batch_size) {
    char body[RESPONSE_BODY_MAX];
    char resp[RESPONSE_BODY_MAX + 256];

    int body_len = snprintf(body, sizeof(body),
        "{\"input\":\"%s\",\"tokens\":%d,%s,\"inference_time_us\":%ld,\"batch_size\":%d}",
        json_escape(input).c_str(), tokens, result, elapsed_us, batch_size);
    if (body_len >= (int)sizeof(body)) {
        const char* r500 = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
        fprintf(stderr, "[Server] response of %d bytes does not fit\n", body_len);
        send(fd, r500, strlen(r500), MSG_NOSIGNAL);
        return;
    }

    int len = snprintf(resp, sizeof(resp),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %d\r\n"
        "Connection: keep-alive\r\n\r\n%s", body_len, body);
    send(fd, resp, len, MSG_NOSIGNAL);
}

/* ─── Parse "POST /inference" with a JSON {"prompt": "..."} or plain-text body ─── */
#define POST_PROMPT_MAX 800   /* same limit as GAZSI */

static const char* skip_space(const char* p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static int parse_hex4(const char* p, const char* end) {
    int value = 0;
    if (end - p < 4) return -1;
    for (int i = 0; i < 4; i++) {
        if (!isxdigit((unsigned char)p[i])) return -1;
        value = value * 16 + (isdigit((unsigned char)p[i]) ? p[i] - '0' : tolower(p[i]) - 'a' + 10);
    }
    return value;
}

static void append_utf8(std::string& out, int c) {
    if (c < 0x80) {
        out += (char)c;
    } else if (c < 0x800) {
        out += (char)(0xC0 | c >> 6);
        out += (char)(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        out += (char)(0xE0 | c >> 12);
        out += (char)(0x80 | (c >> 6 & 0x3F));
        out += (char)(0x80 | (c & 0x3F));
    } else {
        out += (char)(0xF0 | c >> 18);
        out += (char)(0x80 | (c >> 12 & 0x3F));
        out += (char)(0x80 | (c >> 6 & 0x3F));
        out += (char)(0x80 | (c & 0x3F));
    }
}

/* p is at the opening quote. Returns the position after the closing quote, or nullptr. */
static const char* parse_json_string(const char* p, const char* end, std::string& out) {
    static const char from[] = "\"\\/bfnrt", to[] = "\"\\/\b\f\n\r\t";

    out.clear();
    for (p++; p < end && *p != '"'; p++) {
        if ((unsigned char)*p < 0x20) return nullptr;
        if (*p != '\\') { out += *p; continue; }
        if (++p == end) return nullptr;
        if (*p != 'u') {
            const char* e = (const char*)memchr(from, *p, sizeof(from) - 1);
            if (!e) return nullptr;
            out += to[e - from];
            continue;
        }
        int c = parse_hex4(p + 1, end);
        if (c <= 0 || (c >= 0xDC00 && c < 0xE000)) return nullptr;
        p += 4;
        if (c >= 0xD800 && c < 0xDC00) {   /* the other half must follow */
            int low = end - p > 6 && p[1] == '\\' && p[2] == 'u' ? parse_hex4(p + 3, end) : -1;
            if (low < 0xDC00 || low >= 0xE000) return nullptr;
            c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
            p += 6;
        }
        append_utf8(out, c);
    }
    return p < end ? p + 1 : nullptr;
}

/* Skip a value this server does not use. Returns the ',' or '}' after it, or nullptr. */
static const char* skip_json_value(const char* p, const char* end) {
    std::string open, ignored;
    const char* start = p;

    while (p < end) {
        if (open.empty() && (*p == ',' || *p == '}')) return p > start ? p : nullptr;
        if (*p == '"') {
            p = parse_json_string(p, end, ignored);
            if (!p) return nullptr;
            continue;
        }
        if (*p == '{' || *p == '[') {
            open += *p == '{' ? '}' : ']';
        } else if (*p == '}' || *p == ']') {
            if (open.empty() || open.back() != *p) return nullptr;
            open.pop_back();
        }
        p++;
    }
    return nullptr;
}

/* Take the top-level string "prompt" out of a JSON object; p is at its '{' */
static bool parse_json_prompt(const char* p, const char* end, std::string& prompt) {
    std::string key;
    bool found = false;

    do {
        p = skip_space(p + 1, end);
        if (p == end || *p != '"' || !(p = parse_json_string(p, end, key))) return false;
        p = skip_space(p, end);
        if (p == end || *p != ':') return false;
        p = skip_space(p + 1, end);
        if (key == "prompt") {
            if (found || p == end || *p != '"') return false;
            p = parse_json_string(p, end, prompt);
            found = true;
        } else {
            p = skip_json_value(p, end);
        }
        if (!p) return false;
        p = skip_space(p, end);
    } while (p < end && *p == ',');

    return found && p < end && *p == '}' && skip_space(p + 1, end) == end;
}

/* Value of Content-Length, or -411 when absent and -400 when malformed */
static long parse_content_length(const char* p, const char* end) {
    long length = -411;

    while ((p = (const char*)memmem(p, end - p, "\r\n", 2)) != nullptr) {
        p += 2;
        if (end - p >= 18 && strncasecmp(p, "Transfer-Encoding:", 18) == 0) return -411;
        if (end - p < 15 || strncasecmp(p, "Content-Length:", 15) != 0) continue;
        if (length >= 0) return -400;
        for (p += 15; *p == ' ' || *p == '\t'; p++) {}
        const char* digits = p;
        for (length = 0; isdigit((unsigned char)*p); p++)
            length = std::min(length * 10 + (*p - '0'), 1000000000L);
        if (p == digits) return -400;
        while (*p == ' ' || *p == '\t') p++;
        if (*p != '\r') return -400;
    }
    return length;
}

/* Returns 0 while more bytes are needed, 200 with the prompt in data_out, or an HTTP error */
static int parse_post(const char* buf, int len, char* data_out) {
    const char* end = buf + len;
    const char* body = (const char*)memmem(buf, len, "\r\n\r\n", 4);
    if (!body) return len >= RECV_BUF_SIZE - 1 ? 413 : 0;
    body += 4;

    if (strncmp(buf, "POST /inference ", 16) != 0) return 404;
    long length = parse_content_length(buf, body - 2);
    if (length < 0) return (int)-length;
    if (body - buf + length > RECV_BUF_SIZE - 1) return 413;
    if (end - body < length) return 0;
    if (end - body > length) return 400;   /* one request at a time, as for GET */

    std::string prompt;
    const char* first = skip_space(body, end);
    if (first == end) return 400;
    if (*first != '{')
        prompt.assign(body, end);
    else if (!parse_json_prompt(first, end, prompt))
        return 400;
    if (prompt.empty() || prompt.find('\0') != std::string::npos) return 400;
    if (prompt.size() > POST_PROMPT_MAX) return 413;
    memcpy(data_out, prompt.c_str(), prompt.size() + 1);
    return 200;
}

static const char* post_error(int status) {
    switch (status) {
    case 404: return "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    case 411: return "HTTP/1.1 411 Length Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    case 413: return "HTTP/1.1 413 Content Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    default:  return "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    }
}

/* ─── Connection state for epoll ─── */
struct ConnState {
    int fd;
    char buf[RECV_BUF_SIZE];
    int buf_len;
    bool is_health;
    int in_flight = 0;      /* batched requests not answered yet */
    bool closing = false;   /* close once in_flight drops to zero */
};

/* ─── Batched inference (--max-batch) ───
 *
 * Each epoll round queues every request that is ready, then sends at most
 * max_batch of them to the GPU as one batch. With -O there is one CUDA Graph
 * per batch size, covering H2D, TensorRT and D2H like the batch-one graph.
 */
#define MAX_BATCH_SIZE 8

/* Match GAZSI: gpu_pipeline.h and GAZSI_TOKENIZE_MAX in ring_buffer.h */
#define GPT2_VOCAB_SIZE 50257
#define GPT2_EOT_ID 50256
#define GPT2_IDS_MAX_BYTES 512

#define CUDA_REQUIRE(call) do {                                              \
    cudaError_t err_ = (call);                                               \
    if (err_ != cudaSuccess) {                                               \
        fprintf(stderr, "[BATCH] %s: %s\n", #call, cudaGetErrorString(err_)); \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define TRT_REQUIRE(call) do {                                               \
    if (!(call)) {                                                           \
        fprintf(stderr, "[BATCH] %s failed\n", #call);                       \
        exit(1);                                                             \
    }                                                                        \
} while (0)

struct PendingRequest {
    ConnState* conn;
    std::string input;
    uint64_t queued_ns;   /* when the full request had been read from the socket */
    int tokens;
};

static cudaGraphExec_t g_batch_graphs[MAX_BATCH_SIZE + 1] = {};

/* Per-batch statistics, enabled by BASELINE_STATS_CSV=<output path> */
struct BatchRecord {
    uint64_t start_unix_ns;
    uint64_t queue_ns, tokenize_ns, submit_ns, wait_ns, respond_ns;
    float h2d_us, infer_us, d2h_us;   /* only without a graph */
    int batch_size;
    /* only with --pipeline */
    int early_requests;               /* prepared while the GPU was still running earlier work */
    bool queued_ahead;                /* launched before the previous batch had finished */
    uint64_t prepare_ahead_ns;        /* first request prepared this long before the previous batch finished */
    uint64_t launch_ahead_ns;         /* launched this long before the previous batch finished */
    uint64_t host_work_ns;            /* CPU work since the previous launch, polling excluded */
    float gpu_gap_us, gpu_run_us;     /* GPU clock: idle before this batch, and its own run */
};
static const char* g_stats_path = nullptr;
static std::vector<BatchRecord> g_stats;
static cudaEvent_t g_gpu_events[4] = {};

/* Official GPT-2 token text, already JSON-escaped (same file as GAZSI) */
static std::vector<uint32_t> g_decode_offsets;
static std::vector<char> g_decode_bytes;

static bool load_gpt2_decode_table() {
    const char* path = getenv("GAZSI_GPT2_DECODE_TABLE");
    if (!path || path[0] == '\0') {
        fprintf(stderr, "next_token_id engine requires GAZSI_GPT2_DECODE_TABLE\n");
        return false;
    }

    struct { char magic[8]; uint32_t vocab_size, bytes_size; } header = {};
    std::ifstream file(path, std::ios::binary);
    file.read((char*)&header, sizeof(header));
    if (!file || memcmp(header.magic, "GZGPT2D1", 8) != 0 ||
        header.vocab_size != GPT2_VOCAB_SIZE) {
        fprintf(stderr, "Invalid GPT-2 decode table: %s\n", path);
        return false;
    }

    g_decode_offsets.resize((size_t)header.vocab_size + 1);
    g_decode_bytes.resize(header.bytes_size);
    file.read((char*)g_decode_offsets.data(), g_decode_offsets.size() * sizeof(uint32_t));
    file.read(g_decode_bytes.data(), g_decode_bytes.size());
    if (!file || !std::is_sorted(g_decode_offsets.begin(), g_decode_offsets.end()) ||
        g_decode_offsets.back() != header.bytes_size) {
        fprintf(stderr, "Corrupt GPT-2 decode table: %s\n", path);
        return false;
    }
    return true;
}

/* Parse the digits after "ids:" (same rules as gazsi_parse_gpt2_ids) */
static int parse_gpt2_ids(const std::string& text, int64_t* ids, int64_t* mask) {
    memset(ids, 0, SEQUENCE_LENGTH * sizeof(int64_t));
    memset(mask, 0, SEQUENCE_LENGTH * sizeof(int64_t));

    size_t pos = 4;
    int count = 0;
    bool valid = text.size() > pos;

    while (valid && pos < text.size() && count < SEQUENCE_LENGTH) {
        int64_t value = 0;
        size_t first = pos;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9' && value < GPT2_VOCAB_SIZE)
            value = value * 10 + (text[pos++] - '0');
        valid = pos > first && value < GPT2_VOCAB_SIZE;
        ids[count] = value;
        mask[count++] = 1;
        if (pos < text.size())  /* a comma must be followed by another ID */
            valid = valid && text[pos++] == ',' && pos < text.size();
    }
    if (valid)
        return count;

    /* Malformed input becomes a single end-of-text token, as in GAZSI */
    memset(ids, 0, SEQUENCE_LENGTH * sizeof(int64_t));
    memset(mask, 0, SEQUENCE_LENGTH * sizeof(int64_t));
    ids[0] = GPT2_EOT_ID;
    mask[0] = 1;
    return 1;
}

static int tokenize_request(std::string& input, int64_t* ids, int64_t* mask) {
    if (input.compare(0, 4, "ids:") != 0)
        return tokenize_text(input.c_str(), ids, mask);
    if (input.size() <= GPT2_IDS_MAX_BYTES)
        return parse_gpt2_ids(input, ids, mask);

    input.resize(GPT2_IDS_MAX_BYTES);
    int count = parse_gpt2_ids(input, ids, mask);
    drop_partial_utf8(&input[0]);   /* only the echoed text changes */
    input.resize(strlen(input.c_str()));
    return count;
}

static void bind_batch(ModelContext* m, int bs) {
    nvinfer1::Dims dims;
    dims.nbDims = 2;
    dims.d[0] = bs;
    dims.d[1] = SEQUENCE_LENGTH;

    TRT_REQUIRE(m->context->setInputShape("input_ids", dims));
    TRT_REQUIRE(m->context->setInputShape("attention_mask", dims));
    TRT_REQUIRE(m->context->setTensorAddress("input_ids", m->d_input_ids));
    TRT_REQUIRE(m->context->setTensorAddress("attention_mask", m->d_attention_mask));
    if (m->has_token_type_ids) {
        TRT_REQUIRE(m->context->setInputShape("token_type_ids", dims));
        TRT_REQUIRE(m->context->setTensorAddress("token_type_ids", m->d_token_type_ids));
    }
    if (m->has_position_ids)
        TRT_REQUIRE(m->context->setTensorAddress(m->position_ids_name.c_str(), m->d_position_ids));
    TRT_REQUIRE(m->context->setTensorAddress(m->output_tensor_name.c_str(), m->d_output));
    if (m->has_pooler_output)
        TRT_REQUIRE(m->context->setTensorAddress(m->pooler_tensor_name.c_str(), m->d_pooler_output));
}

static void mark_gpu_event(ModelContext* m, int i) {
    if (g_gpu_events[i])
        CUDA_REQUIRE(cudaEventRecord(g_gpu_events[i], m->stream));
}

/* H2D, inference and D2H for one batch, all asynchronous on m->stream */
static void enqueue_batch(ModelContext* m, int bs) {
    size_t in_sz = (size_t)bs * SEQUENCE_LENGTH * sizeof(int64_t);

    mark_gpu_event(m, 0);
    CUDA_REQUIRE(cudaMemcpyAsync(m->d_input_ids, m->h_input_ids, in_sz, cudaMemcpyHostToDevice, m->stream));
    CUDA_REQUIRE(cudaMemcpyAsync(m->d_attention_mask, m->h_attention_mask, in_sz, cudaMemcpyHostToDevice, m->stream));
    mark_gpu_event(m, 1);
    TRT_REQUIRE(m->context->enqueueV3(m->stream));
    mark_gpu_event(m, 2);
    /* One row per request: skip the rest of the sequence in the output tensor */
    CUDA_REQUIRE(cudaMemcpy2DAsync(m->h_output, m->output_bytes, m->d_output, m->output_stride,
                                   m->output_bytes, bs, cudaMemcpyDeviceToHost, m->stream));
    mark_gpu_event(m, 3);
}

/* Set up every batch size with the buffers m points to now; with -O, one graph each */
static void capture_batch_graphs(ModelContext* m, cudaGraphExec_t* graphs) {
    for (int bs = 1; bs <= m->max_batch; bs++) {
        /* Run once outside capture so TensorRT finishes its lazy setup */
        bind_batch(m, bs);
        enqueue_batch(m, bs);
        CUDA_REQUIRE(cudaStreamSynchronize(m->stream));
        if (!g_optimized)
            continue;

        cudaGraph_t graph;
        CUDA_REQUIRE(cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeGlobal));
        enqueue_batch(m, bs);
        CUDA_REQUIRE(cudaStreamEndCapture(m->stream, &graph));
        CUDA_REQUIRE(cudaGraphInstantiate(&graphs[bs], graph, 0));
        CUDA_REQUIRE(cudaGraphDestroy(graph));
        CUDA_REQUIRE(cudaGraphLaunch(graphs[bs], m->stream));
        CUDA_REQUIRE(cudaStreamSynchronize(m->stream));
    }
}

static bool init_batching(ModelContext* m) {
    auto max_shape = m->engine->getProfileShape("input_ids", 0, nvinfer1::OptProfileSelector::kMAX);
    if (max_shape.nbDims != 2 || max_shape.d[0] < m->max_batch) {
        fprintf(stderr, "Engine does not support --max-batch %d\n", m->max_batch);
        return false;
    }
    if (m->output_is_next_token &&
        m->engine->getTensorDataType("next_token_id") != nvinfer1::DataType::kINT64) {
        fprintf(stderr, "next_token_id must be INT64\n");
        return false;
    }
    if (m->output_is_next_token && !load_gpt2_decode_table())
        return false;

    if (m->has_position_ids) {
        m->h_position_ids = (int64_t)SEQUENCE_LENGTH;
        CUDA_REQUIRE(cudaMemcpy(m->d_position_ids, &m->h_position_ids,
                                sizeof(int64_t), cudaMemcpyHostToDevice));
    }

    capture_batch_graphs(m, g_batch_graphs);

    g_stats_path = getenv("BASELINE_STATS_CSV");
    if (g_stats_path) {
        g_stats.reserve(1 << 20);
        for (int i = 0; i < 4 && !g_optimized; i++)
            CUDA_REQUIRE(cudaEventCreate(&g_gpu_events[i]));
    }
    return true;
}

/* Run the first bs pending requests; results land packed in m->h_output */
static long run_batch(ModelContext* m, std::deque<PendingRequest>& pending, int bs, BatchRecord* rec) {
    uint64_t p0 = ts_ns();

    for (int i = 0; i < bs; i++)
        pending[i].tokens = tokenize_request(pending[i].input,
                                             m->h_input_ids + i * SEQUENCE_LENGTH,
                                             m->h_attention_mask + i * SEQUENCE_LENGTH);

    uint64_t p1 = rec ? ts_ns() : 0;

    if (g_optimized) {
        CUDA_REQUIRE(cudaGraphLaunch(g_batch_graphs[bs], m->stream));
    } else {
        bind_batch(m, bs);
        enqueue_batch(m, bs);
    }

    uint64_t p2 = rec ? ts_ns() : 0;

    CUDA_REQUIRE(cudaStreamSynchronize(m->stream));

    uint64_t p3 = ts_ns();

    if (rec) {
        rec->batch_size = bs;
        rec->queue_ns = p0 - pending.front().queued_ns;
        rec->tokenize_ns = p1 - p0;
        rec->submit_ns = p2 - p1;
        rec->wait_ns = p3 - p2;
        float ms[3] = {};
        for (int i = 0; i < 3 && g_gpu_events[i]; i++)
            CUDA_REQUIRE(cudaEventElapsedTime(&ms[i], g_gpu_events[i], g_gpu_events[i + 1]));
        rec->h2d_us = ms[0] * 1000.0f;
        rec->infer_us = ms[1] * 1000.0f;
        rec->d2h_us = ms[2] * 1000.0f;
    }
    return (long)((p3 - p0) / 1000);
}

static void close_if_done(ConnState* conn) {
    if (!conn->closing || conn->in_flight > 0)
        return;
    close(conn->fd);  /* also removes it from the epoll set */
    delete conn;
}

static void send_batch_response(ModelContext* m, const float* output, const PendingRequest& req, int row, int bs, long elapsed_us) {
    char result[RESPONSE_BODY_MAX];

    if (m->output_is_next_token) {
        int64_t id = ((const int64_t*)output)[row];
        const char* text = "";
        int text_len = 0;
        if (id >= 0 && id < GPT2_VOCAB_SIZE) {
            text = g_decode_bytes.data() + g_decode_offsets[id];
            text_len = (int)(g_decode_offsets[id + 1] - g_decode_offsets[id]);
        }
        /* the table already holds JSON-escaped text */
        snprintf(result, sizeof(result), "\"next_token_id\":%lld,\"next_token\":\"%.*s\"",
                 (long long)id, text_len, text);
    } else {
        const float* emb = output + row * (m->output_bytes / sizeof(float));
        snprintf(result, sizeof(result), "\"embedding_sample\":[%.6f,%.6f,%.6f]", emb[0], emb[1], emb[2]);
    }
    send_result(req.conn->fd, req.input.c_str(), req.tokens, result, elapsed_us, bs);
}

/* Time left before the pending requests must be sent; 0 means send now */
static uint64_t batch_wait_left_ns(ModelContext* m, const std::deque<PendingRequest>& pending, uint64_t wait_ns) {
    if ((int)pending.size() >= m->max_batch)
        return 0;
    uint64_t age_ns = ts_ns() - pending.front().queued_ns;
    return age_ns >= wait_ns ? 0 : wait_ns - age_ns;
}

static void dispatch_batch(ModelContext* m, std::deque<PendingRequest>& pending) {
    int bs = std::min(m->max_batch, (int)pending.size());
    BatchRecord rec = {};

    if (g_stats_path) {
        struct timespec now;
        clock_gettime(CLOCK_REALTIME, &now);
        rec.start_unix_ns = (uint64_t)now.tv_sec * 1000000000ULL + now.tv_nsec;
    }

    long elapsed_us = run_batch(m, pending, bs, g_stats_path ? &rec : nullptr);

    uint64_t p0 = g_stats_path ? ts_ns() : 0;
    for (int i = 0; i < bs; i++) {
        send_batch_response(m, m->h_output, pending.front(), i, bs, elapsed_us);
        ConnState* conn = pending.front().conn;
        pending.pop_front();
        conn->in_flight--;
        close_if_done(conn);
    }
    if (g_stats_path) {
        rec.respond_ns = ts_ns() - p0;
        g_stats.push_back(rec);
    }
}

/* ─── Pipelined batches (--pipeline N) ───
 *
 * The same single thread keeps receiving, parsing and tokenizing while the GPU
 * runs. Each batch owns one slot of pinned buffers from its first request until
 * its last reply, so preparing the next batch never touches a running one:
 *
 *   batches [answered, completed)  replies being sent
 *           [completed, launched)  on the GPU, in launch order on one stream
 *           launched               being filled
 *
 * An idle GPU gets whatever is ready, as without --pipeline. With N = 2, a full
 * batch may also be queued behind the running one; a partial batch never is.
 */
#define PIPELINE_SLOTS 3

struct PipelineSlot {
    int64_t *h_input_ids, *h_attention_mask;
    float *h_output;
    cudaGraphExec_t graphs[MAX_BATCH_SIZE + 1];
    cudaEvent_t started, finished;
    std::vector<PendingRequest> requests;   /* in row order */
    uint64_t first_ready_ns, launched_ns, input_hash;
    BatchRecord rec;
};

static struct {
    int depth;                /* batches the GPU may hold; 0 = no pipeline */
    bool check_slots;         /* BASELINE_CHECK_SLOTS=1: stop if a running batch's input changes */
    PipelineSlot slots[PIPELINE_SLOTS];
    uint64_t launched, completed, answered;
    uint64_t last_done_ns, work_ns;
} g_pipe = {};

static PipelineSlot& pipeline_slot(uint64_t batch) { return g_pipe.slots[batch % PIPELINE_SLOTS]; }

static bool pipeline_running() { return g_pipe.launched != g_pipe.completed; }

/* True while the GPU has not finished everything launched so far */
static bool gpu_busy() {
    if (!pipeline_running()) return false;
    cudaError_t state = cudaEventQuery(pipeline_slot(g_pipe.launched - 1).finished);
    if (state != cudaErrorNotReady) CUDA_REQUIRE(state);
    return state == cudaErrorNotReady;
}

static uint64_t hash_slot_input(const PipelineSlot& s) {
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < s.requests.size() * SEQUENCE_LENGTH; i++)
        hash = (hash ^ (uint64_t)(s.h_input_ids[i] * 2 + s.h_attention_mask[i])) * 1099511628211ULL;
    return hash;
}

/* One set of buffers and one graph per batch size for every slot */
static void init_pipeline(ModelContext* m) {
    const ModelContext::Buffers original = m->buffers();
    size_t in_sz = (size_t)m->max_batch * SEQUENCE_LENGTH * sizeof(int64_t);

    for (PipelineSlot& s : g_pipe.slots) {
        CUDA_REQUIRE(cudaMalloc(&m->d_input_ids, in_sz));
        CUDA_REQUIRE(cudaMalloc(&m->d_attention_mask, in_sz));
        CUDA_REQUIRE(cudaMalloc(&m->d_output, m->max_batch * m->output_stride));
        CUDA_REQUIRE(cudaHostAlloc((void**)&m->h_input_ids, in_sz, cudaHostAllocDefault));
        CUDA_REQUIRE(cudaHostAlloc((void**)&m->h_attention_mask, in_sz, cudaHostAllocDefault));
        CUDA_REQUIRE(cudaHostAlloc((void**)&m->h_output, m->max_batch * m->output_bytes, cudaHostAllocDefault));
        capture_batch_graphs(m, s.graphs);
        s.h_input_ids = m->h_input_ids;
        s.h_attention_mask = m->h_attention_mask;
        s.h_output = m->h_output;
        CUDA_REQUIRE(cudaEventCreate(&s.started));
        CUDA_REQUIRE(cudaEventCreate(&s.finished));
    }
    m->set_buffers(original);
}

/* Move waiting requests into the slot being filled and tokenize them in place */
static bool pipeline_fill(ModelContext* m, std::deque<PendingRequest>& pending) {
    if (pending.empty() || g_pipe.launched - g_pipe.answered == PIPELINE_SLOTS)
        return false;

    PipelineSlot& s = pipeline_slot(g_pipe.launched);
    bool moved = false;
    while (!pending.empty() && (int)s.requests.size() < m->max_batch) {
        size_t at = s.requests.size() * SEQUENCE_LENGTH;
        uint64_t p0 = ts_ns();
        s.requests.push_back(std::move(pending.front()));
        pending.pop_front();
        PendingRequest& req = s.requests.back();
        req.tokens = tokenize_request(req.input, s.h_input_ids + at, s.h_attention_mask + at);
        uint64_t p1 = ts_ns();
        if (at == 0) s.first_ready_ns = p1;
        s.rec.tokenize_ns += p1 - p0;
        s.rec.early_requests += gpu_busy();
        moved = true;
    }
    return moved;
}

static bool pipeline_launch(ModelContext* m) {
    PipelineSlot& s = pipeline_slot(g_pipe.launched);
    int running = (int)(g_pipe.launched - g_pipe.completed);
    if (g_pipe.launched - g_pipe.answered == PIPELINE_SLOTS || s.requests.empty())
        return false;
    int bs = (int)s.requests.size();
    if (running > 0 && (running >= g_pipe.depth || bs < m->max_batch))
        return false;

    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    s.rec.start_unix_ns = (uint64_t)now.tv_sec * 1000000000ULL + now.tv_nsec;
    s.rec.batch_size = bs;
    s.rec.queued_ahead = gpu_busy();
    s.rec.host_work_ns = g_pipe.work_ns;
    g_pipe.work_ns = 0;
    if (g_pipe.check_slots) s.input_hash = hash_slot_input(s);

    s.launched_ns = ts_ns();
    s.rec.queue_ns = s.launched_ns - s.requests.front().queued_ns;
    if (g_stats_path) CUDA_REQUIRE(cudaEventRecord(s.started, m->stream));
    CUDA_REQUIRE(cudaGraphLaunch(s.graphs[bs], m->stream));
    CUDA_REQUIRE(cudaEventRecord(s.finished, m->stream));
    s.rec.submit_ns = ts_ns() - s.launched_ns;
    g_pipe.launched++;
    return true;
}

/* Take the oldest batch off the GPU if it has finished */
static bool pipeline_complete() {
    if (!pipeline_running())
        return false;
    PipelineSlot& s = pipeline_slot(g_pipe.completed);
    cudaError_t state = cudaEventQuery(s.finished);
    if (state == cudaErrorNotReady)
        return false;
    CUDA_REQUIRE(state);

    uint64_t done = ts_ns(), before = g_pipe.last_done_ns;
    s.rec.wait_ns = done - s.launched_ns - s.rec.submit_ns;
    s.rec.prepare_ahead_ns = before > s.first_ready_ns ? before - s.first_ready_ns : 0;
    s.rec.launch_ahead_ns = before > s.launched_ns ? before - s.launched_ns : 0;
    g_pipe.last_done_ns = done;
    if (g_pipe.check_slots && hash_slot_input(s) != s.input_hash) {
        fprintf(stderr, "[PIPELINE] input of a running batch changed\n");
        exit(1);
    }
    if (g_stats_path) {
        float ms = 0;
        if (g_pipe.completed > 0)
            CUDA_REQUIRE(cudaEventElapsedTime(&ms, pipeline_slot(g_pipe.completed - 1).finished, s.started));
        s.rec.gpu_gap_us = ms * 1000.0f;
        CUDA_REQUIRE(cudaEventElapsedTime(&ms, s.started, s.finished));
        s.rec.gpu_run_us = ms * 1000.0f;
    }
    g_pipe.completed++;
    return true;
}

static void pipeline_answer(ModelContext* m) {
    PipelineSlot& s = pipeline_slot(g_pipe.answered);
    int bs = (int)s.requests.size();
    long elapsed_us = (long)((s.rec.submit_ns + s.rec.wait_ns) / 1000);

    uint64_t p0 = ts_ns();
    for (int i = 0; i < bs; i++) {
        ConnState* conn = s.requests[i].conn;
        send_batch_response(m, s.h_output, s.requests[i], i, bs, elapsed_us);
        conn->in_flight--;
        close_if_done(conn);
    }
    s.rec.respond_ns = ts_ns() - p0;
    if (g_stats_path) g_stats.push_back(s.rec);
    s.requests.clear();
    s.rec = {};
    g_pipe.answered++;
}

/* The GPU gets its next batch before the finished one is answered */
static bool pipeline_step(ModelContext* m, std::deque<PendingRequest>& pending) {
    bool finished = pipeline_complete();
    bool worked = pipeline_fill(m, pending);
    worked |= pipeline_launch(m);
    if (finished) pipeline_answer(m);
    return worked || finished;
}

static void dump_batch_stats(ModelContext* m) {
    if (!g_stats_path)
        return;

    const size_t h2d = 2 * SEQUENCE_LENGTH * sizeof(int64_t);  /* per request */
    FILE* csv = fopen(g_stats_path, "w");
    if (!csv) {
        perror(g_stats_path);
        return;
    }
    fprintf(csv, "start_unix_ns,batch_size,queue_us,tokenize_us,submit_us,gpu_wait_us,respond_us,"
                 "gpu_h2d_us,gpu_infer_us,gpu_d2h_us,h2d_bytes,d2h_bytes%s\n", g_pipe.depth
                 ? ",early_requests,queued_ahead,prepare_ahead_us,launch_ahead_us,host_work_us,gpu_gap_us,gpu_run_us" : "");

    struct { uint64_t batches; double us[5]; } sum[MAX_BATCH_SIZE + 1] = {};
    uint64_t requests = 0;
    for (const BatchRecord& r : g_stats) {
        double us[5] = {r.queue_ns / 1e3, r.tokenize_ns / 1e3, r.submit_ns / 1e3,
                        r.wait_ns / 1e3, r.respond_ns / 1e3};
        fprintf(csv, "%llu,%d,%.3f,%.3f,%.3f,%.3f,%.3f,", (unsigned long long)r.start_unix_ns,
                r.batch_size, us[0], us[1], us[2], us[3], us[4]);
        if (g_gpu_events[0])
            fprintf(csv, "%.3f,%.3f,%.3f,", r.h2d_us, r.infer_us, r.d2h_us);
        else
            fprintf(csv, ",,,");  /* one graph covers all three */
        fprintf(csv, "%zu,%zu", r.batch_size * h2d, r.batch_size * m->output_bytes);
        if (g_pipe.depth)
            fprintf(csv, ",%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f", r.early_requests, r.queued_ahead, r.prepare_ahead_ns / 1e3,
                    r.launch_ahead_ns / 1e3, r.host_work_ns / 1e3, r.gpu_gap_us, r.gpu_run_us);
        fprintf(csv, "\n");

        requests += r.batch_size;
        sum[r.batch_size].batches++;
        for (int k = 0; k < 5; k++)
            sum[r.batch_size].us[k] += us[k];
    }
    fclose(csv);

    fprintf(stderr, "[STATS] requests=%llu batches=%zu mean_batch=%.3f h2d_bytes_per_request=%zu d2h_bytes_per_request=%zu\n",
            (unsigned long long)requests, g_stats.size(),
            g_stats.empty() ? 0.0 : (double)requests / g_stats.size(), h2d, m->output_bytes);
    for (int bs = 1; bs <= MAX_BATCH_SIZE; bs++) {
        double n = (double)sum[bs].batches;
        if (n > 0)
            fprintf(stderr, "[STATS] batch=%d count=%.0f queue=%.1fus tokenize=%.1fus submit=%.1fus gpu_wait=%.1fus respond=%.1fus\n",
                    bs, n, sum[bs].us[0] / n, sum[bs].us[1] / n, sum[bs].us[2] / n,
                    sum[bs].us[3] / n, sum[bs].us[4] / n);
    }
}

/* ─── Main server loop ─── */
static void serve(ModelContext* model, int port, uint64_t batch_wait_ns) {
    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) { perror("socket"); exit(1); }

    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));

    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = INADDR_ANY;

    if (bind(listen_fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) { perror("bind"); exit(1); }
    if (listen(listen_fd, 1024) < 0) { perror("listen"); exit(1); }
    set_nonblocking(listen_fd);

    int epfd = epoll_create1(0);
    struct epoll_event ev;
    ev.events = EPOLLIN;
    ev.data.ptr = nullptr;  /* nullptr = listen socket */
    epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd, &ev);

    struct epoll_event events[MAX_EVENTS];
    float emb[3];
    char data_buf[1024];
    char resp_buf[2048];
    const bool batching = model->max_batch > 0;
    std::deque<PendingRequest> pending;

    fprintf(stderr, "[Server] Listening on :%d (epoll, single-thread, TRT %d-dim)\n",
            port, model->embedding_dim);

    while (!g_quit.load()) {
        int n;
        if (batching) {
            uint64_t left_ns = pipeline_running() ? 0 : pending.empty()
                ? 100000000ULL : batch_wait_left_ns(model, pending, batch_wait_ns);
            struct timespec timeout = {(time_t)(left_ns / 1000000000ULL),
                                       (long)(left_ns % 1000000000ULL)};
            n = epoll_pwait2(epfd, events, MAX_EVENTS, &timeout, nullptr);
        } else {
            n = epoll_wait(epfd, events, MAX_EVENTS, 100);
        }

        uint64_t round_ns = g_pipe.depth ? ts_ns() : 0;
        for (int i = 0; i < n; i++) {
            if (events[i].data.ptr == nullptr) {
                /* Accept new connections */
                while (true) {
                    int cfd = accept(listen_fd, NULL, NULL);
                    if (cfd < 0) break;

                    /* TCP_NODELAY for low latency */
                    int one = 1;
                    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    set_nonblocking(cfd);

                    auto* conn = new ConnState{cfd, {}, 0, false};
                    struct epoll_event cev;
                    cev.events = EPOLLIN | EPOLLET;
                    cev.data.ptr = conn;
                    epoll_ctl(epfd, EPOLL_CTL_ADD, cfd, &cev);
                }
            } else {
                auto* conn = (ConnState*)events[i].data.ptr;

                /* Read request */
                while (true) {
                    int r = recv(conn->fd, conn->buf + conn->buf_len,
                                 RECV_BUF_SIZE - conn->buf_len - 1, 0);
                    if (batching && (r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR)))
                        conn->closing = true;
                    if (r <= 0) break;
                    conn->buf_len += r;
                }
                conn->buf[conn->buf_len] = '\0';

                /* Check for complete HTTP request */
                bool is_post = strncmp(conn->buf, "POST ", 5) == 0;
                int post_status = is_post ? parse_post(conn->buf, conn->buf_len, data_buf) : 0;
                if (is_post ? post_status != 0 : strstr(conn->buf, "\r\n\r\n") != nullptr) {
                    bool is_health = !is_post && (strstr(conn->buf, "GET /health") != nullptr);

                    if (is_health) {
                        int body_len = snprintf(resp_buf + 256, 1024,
                            "{\"status\":\"ok\",\"engine\":\"TRT-10.4\",\"embed_dim\":%d}",
                            model->embedding_dim);
                        int hdr_len = snprintf(resp_buf, 256,
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: application/json\r\n"
                            "Content-Length: %d\r\n"
                            "Connection: keep-alive\r\n\r\n", body_len);
                        /* Move body right after header */
                        memmove(resp_buf + hdr_len, resp_buf + 256, body_len);
                        send(conn->fd, resp_buf, hdr_len + body_len, MSG_NOSIGNAL);
                    } else if (batching && (is_post ? post_status == 200 : parse_request(conn->buf, conn->buf_len, data_buf, sizeof(data_buf)))) {
                        pending.push_back({conn, data_buf, ts_ns(), 0});
                        conn->in_flight++;
                    } else if (is_post ? post_status == 200 : parse_request(conn->buf, conn->buf_len, data_buf, sizeof(data_buf))) {
                        int tokens;
                        long inf_us;
                        if (g_optimized)
                            run_inference_optimized(model, data_buf, emb, &tokens, &inf_us);
                        else
                            run_inference(model, data_buf, emb, &tokens, &inf_us);

                        char result[256];
                        snprintf(result, sizeof(result), "\"embedding_sample\":[%.6f,%.6f,%.6f]", emb[0], emb[1], emb[2]);
                        send_result(conn->fd, data_buf, tokens, result, inf_us, 1);
                    } else {
                        const char* error = post_error(is_post ? post_status : 404);
                        send(conn->fd, error, strlen(error), MSG_NOSIGNAL);
                        if (conn->in_flight > 0) {
                            conn->closing = true;
                            continue;
                        }
                        epoll_ctl(epfd, EPOLL_CTL_DEL, conn->fd, nullptr);
                        close(conn->fd);
                        delete conn;
                        continue;
                    }

                    /* Reset buffer for keep-alive */
                    conn->buf_len = 0;
                }
                close_if_done(conn);
            }
        }

        if (g_pipe.depth) {
            if (pipeline_step(model, pending) || n > 0)
                g_pipe.work_ns += ts_ns() - round_ns;
        } else if (!pending.empty() && batch_wait_left_ns(model, pending, batch_wait_ns) == 0) {
            dispatch_batch(model, pending);
        }
    }
    while (pipeline_running())   /* answer what the GPU still holds */
        pipeline_step(model, pending);

    close(listen_fd);
    close(epfd);
}

/* ─── Signal handler ─── */
static void sig_handler(int) { g_quit.store(true); }

/* ─── Main ─── */
int main(int argc, char* argv[]) {
    const char* engine_path = nullptr;
    int port = 8090;
    int max_batch = 0;
    int batch_wait_us = 0;
    int pipeline = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-e") == 0 && i + 1 < argc) engine_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "-O") == 0) g_optimized = true;
        else if (strcmp(argv[i], "--max-batch") == 0 && i + 1 < argc) {
            max_batch = atoi(argv[++i]);
            if (max_batch < 1 || max_batch > MAX_BATCH_SIZE) {
                fprintf(stderr, "--max-batch must be 1 to %d\n", MAX_BATCH_SIZE);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--pipeline") == 0 && i + 1 < argc) {
            pipeline = atoi(argv[++i]);
            if (pipeline < 1 || pipeline > PIPELINE_SLOTS - 1) {
                fprintf(stderr, "--pipeline must be 1 to %d\n", PIPELINE_SLOTS - 1);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--batch-wait-us") == 0 && i + 1 < argc) {
            batch_wait_us = atoi(argv[++i]);
            if (batch_wait_us < 0) {
                fprintf(stderr, "--batch-wait-us must be 0 or more\n");
                return 1;
            }
        }
    }

    if (pipeline && (max_batch == 0 || batch_wait_us > 0 || !g_optimized)) {
        fprintf(stderr, "--pipeline needs -O and --max-batch, and does not take --batch-wait-us\n");
        return 1;
    }

    if (!engine_path) {
        fprintf(stderr, "Usage: %s -e <engine_path> [-p port] [-O] "
                "[--max-batch 1-%d [--batch-wait-us US | --pipeline 1-%d]]\n", argv[0], MAX_BATCH_SIZE, PIPELINE_SLOTS - 1);
        return 1;
    }
    if (batch_wait_us > 0 && max_batch == 0) {
        fprintf(stderr, "--batch-wait-us needs --max-batch\n");
        return 1;
    }

    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);
    signal(SIGPIPE, SIG_IGN);

    cudaSetDevice(0);
    cudaFree(0);  /* Init CUDA context */

    fprintf(stderr, "Loading engine: %s\n", engine_path);
    ModelContext* model = load_engine(engine_path, max_batch);
    if (!model) {
        fprintf(stderr, "Failed to load engine\n");
        return 1;
    }

    /* Warmup */
    fprintf(stderr, "Warming up (20 inferences)...\n");
    float warmup_emb[3];
    int warmup_tok;
    long warmup_us;
    for (int i = 0; i < 20; i++)
        run_inference(model, "hello world warmup test", warmup_emb, &warmup_tok, &warmup_us);
    fprintf(stderr, "Warmup done. Last inference: %ldus\n", warmup_us);

    if (model->output_is_next_token && max_batch == 0) {
        fprintf(stderr, "next_token_id engines need --max-batch (use --max-batch 1 for batch one)\n");
        return 1;
    }

    if (max_batch > 0) {
        if (!init_batching(model))
            return 1;
        if (pipeline) {
            const char* check = getenv("BASELINE_CHECK_SLOTS");
            init_pipeline(model);
            g_pipe.depth = pipeline;
            g_pipe.check_slots = check && check[0] == '1';
            fprintf(stderr, "[PIPELINE] depth=%d slots=%d check_slots=%d\n", pipeline, PIPELINE_SLOTS, g_pipe.check_slots);
        }
        if (batch_wait_us > 0)
            prctl(PR_SET_TIMERSLACK, 1000);  /* default 50 us slack would stretch short waits */
        fprintf(stderr, "[BATCH] max_batch=%d wait_us=%d cuda_graph=%s output_bytes=%zu output_stride=%zu\n",
                max_batch, batch_wait_us, g_optimized ? "on" : "off",
                model->output_bytes, model->output_stride);
    } else if (g_optimized) {
        fprintf(stderr, "[OPT] Capturing CUDA Graph...\n");
        init_cuda_graph(model);
    }

    /* Exclude engine warm-up and CUDA Graph capture from serving counters. */
    g_copy_bytes = {};

    serve(model, port, (uint64_t)batch_wait_us * 1000ULL);

    if (max_batch > 0) {
        dump_batch_stats(model);
    } else {
        fprintf(stderr,
                "[COPY_BYTES] requests=%lu h2d_tensor_bytes=%lu d2h_tensor_bytes=%lu total_tensor_bytes=%lu\n",
                (unsigned long)g_copy_bytes.requests,
                (unsigned long)g_copy_bytes.h2d_bytes,
                (unsigned long)g_copy_bytes.d2h_bytes,
                (unsigned long)(g_copy_bytes.h2d_bytes + g_copy_bytes.d2h_bytes));
    }
    fprintf(stderr, "Server stopped\n");
    return 0;
}
