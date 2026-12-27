/*
 * GAZSI - Batched Output Regression (real engine)
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Every request of a batch must get the result it gets when it runs alone.
 * Guards the output stride: BERT engines list last_hidden_state [b,128,768]
 * and then pooler_output [b,768]; taking the shape from the last output listed
 * made request b read token b of request 0.
 *
 * Includes tensorrt.cu to reach the bound output tensor and output_stride().
 * No NIC, DOCA or root. Usage: test_batch_output <engine> [staging 0|1]
 */

#include "../inference/tensorrt.cu"

#include <math.h>
#if __has_include("../inference/stage_trace.h")
#define HAVE_SWITCHES 1
#else
#define HAVE_SWITCHES 0
#endif

/* FP16 kernels differ between batch sizes; inputs differ by far more (checked) */
#define TOLERANCE 0.05

static const char *TEXTS[MAX_BATCH_SIZE] = {
	"The movie was wonderful and I would watch it again",
	"Stock prices fell sharply",
	"How do I reset my password on this device",
	"rain",
	"The committee will meet on Tuesday to discuss the annual budget report",
	"My dog refuses to eat dry food",
	"A new planet was discovered orbiting a distant star last year",
	"Please cancel the order",
};

static int checks, failures;

static void check(bool ok, const char *what, int bs, int b)
{
	checks++;
	if (!ok) {
		failures++;
		printf("  FAIL %s (batch %d, request %d)\n", what, bs, b);
	}
}

static double max_diff(const float *a, const float *b, int n)
{
	double worst = 0;
	for (int i = 0; i < n; i++) {
		double d = fabs((double)a[i] - (double)b[i]);
		if (!(d <= worst)) /* also catches NaN */
			worst = d;
	}
	return worst;
}

static struct inference_payload_plane *plane;
static struct inference_ring_buffer *ring;
static struct gazsi_batch_item *items;

/* Run TEXTS[first .. first+bs) as one batch */
static void infer(TensorRT_Model_t *model, int first, int bs)
{
	long us;
	for (int b = 0; b < bs; b++) {
		const char *t = TEXTS[first + b];
		CUDA_CHECK(cudaMemcpy(plane->slots[b].request, t, strlen(t), cudaMemcpyHostToDevice));
		items[b].slot_index = b;
		items[b].record_index = 0;
		items[b].req_offset = 0;
		items[b].req_length = strlen(t);
	}
#if HAVE_SWITCHES
	int rc = batch_infer_device_resident(model, ring, plane, items, bs, &us, nullptr);
#else
	int rc = batch_infer_device_resident(model, ring, plane, items, bs, &us);
#endif
	if (rc != GAZSI_INFER_OK) {
		printf("FATAL: batch %d failed rc=%d\n", bs, rc);
		exit(1);
	}
}

/* What the client would receive: token count, then 3 floats or the token id */
static void served(int b, bool next_token, double out[4])
{
	char body[GAZSI_RESPONSE_STRIDE + 1] = {0};
	CUDA_CHECK(cudaMemcpy(body, plane->slots[b].response, GAZSI_RESPONSE_STRIDE, cudaMemcpyDeviceToHost));
	const char *tok = strstr(body, "\"tokens\":");
	const char *val = strstr(body, next_token ? "\"next_token_id\":" : "\"embedding_sample\":[");
	int want = next_token ? 1 : 3;
	out[1] = out[2] = out[3] = 0;
	if (!tok || !val || sscanf(tok, "\"tokens\":%lf", &out[0]) != 1 ||
	    (next_token ? sscanf(val, "\"next_token_id\":%lf", &out[1])
			: sscanf(val, "\"embedding_sample\":[%lf,%lf,%lf", &out[1], &out[2], &out[3])) != want) {
		printf("FATAL: malformed body: %.100s\n", body);
		exit(1);
	}
}

int main(int argc, char **argv)
{
	if (argc < 2) {
		printf("usage: %s <engine> [staging 0|1]\n", argv[0]);
		return 2;
	}
	CUDA_CHECK(cudaMalloc(&plane, sizeof(*plane)));
	CUDA_CHECK(cudaMemset(plane, 0, sizeof(*plane)));
	CUDA_CHECK(cudaHostAlloc(&ring, sizeof(*ring), cudaHostAllocMapped));
	memset((void *)ring, 0, sizeof(*ring));
	CUDA_CHECK(cudaHostAlloc(&items, MAX_BATCH_SIZE * sizeof(*items), cudaHostAllocMapped));

#if HAVE_SWITCHES
	if (argc > 2 && atoi(argv[2]))
		enable_host_staging();
#endif
	TensorRT_Model_t *handle = init_tensorrt_gpu_buffers(0) == 0 ? load_tensorrt_engine(argv[1]) : NULL;
	if (!handle || init_cuda_graphs_device_resident(handle) != 0)
		return 1;
	auto *model = static_cast<TensorRT_Context *>(handle);
	const bool next_token = model->output_is_next_token;
	const int dim = model->embedding_dim;
	const float *d_out = (const float *)g_batch_buffers[0].d_output;
	printf("output=%s dim=%d stride=%d\n", model->output_tensor_name.c_str(), dim, output_stride(model));

	/* References: each request alone, and every token vector of request 0 */
	std::vector<std::vector<float>> ref(MAX_BATCH_SIZE, std::vector<float>(dim));
	std::vector<float> req0(next_token ? 0 : MAX_BATCH_SIZE * dim), row(dim);
	double ref_body[MAX_BATCH_SIZE][4];
	for (int r = 0; r < MAX_BATCH_SIZE; r++) {
		infer(handle, r, 1);
		served(0, next_token, ref_body[r]);
		if (!next_token)
			CUDA_CHECK(cudaMemcpy(ref[r].data(), d_out, dim * sizeof(float), cudaMemcpyDeviceToHost));
		if (!next_token && r == 0 && model->output_tensor_name == "last_hidden_state")
			CUDA_CHECK(cudaMemcpy(req0.data(), d_out, req0.size() * sizeof(float), cudaMemcpyDeviceToHost));
	}
	if (!next_token) {
		double closest = INFINITY;
		for (int a = 0; a < MAX_BATCH_SIZE; a++)
			for (int b = 0; b < a; b++)
				closest = std::min(closest, max_diff(ref[a].data(), ref[b].data(), dim));
		printf("closest two inputs differ by %.4f, tolerance %.4f\n", closest, TOLERANCE);
		check(closest > 10 * TOLERANCE, "inputs are distinguishable", 1, 0);
	} else {
		bool differ = false;
		printf("token ids alone:");
		for (int r = 0; r < MAX_BATCH_SIZE; r++) {
			printf(" %.0f", ref_body[r][1]);
			differ |= ref_body[r][1] != ref_body[0][1];
		}
		printf("\n");
		check(differ, "inputs are distinguishable", 1, 0);
	}

	for (int bs = 2; bs <= MAX_BATCH_SIZE; bs++) {
		double worst_row = 0, worst_body = 0, as_req0 = 0;
		infer(handle, 0, bs);
		for (int b = 0; b < bs; b++) {
			double body[4];
			served(b, next_token, body);
			check(body[0] == ref_body[b][0], "token count", bs, b);
			double e = 0;
			for (int i = 1; i < 4; i++)
				e = std::max(e, fabs(body[i] - ref_body[b][i]));
			check(next_token ? e == 0 : e <= TOLERANCE, "served result equals batch 1", bs, b);
			worst_body = std::max(worst_body, e);
			if (next_token)
				continue;
			CUDA_CHECK(cudaMemcpy(row.data(), d_out + (size_t)b * output_stride(model),
					      dim * sizeof(float), cudaMemcpyDeviceToHost));
			e = max_diff(row.data(), ref[b].data(), dim);
			check(e <= TOLERANCE, "full output row equals batch 1", bs, b);
			worst_row = std::max(worst_row, e);
			as_req0 = std::max(as_req0, max_diff(row.data(), &req0[b * dim], dim));
		}
		if (next_token)
			printf("batch %d: worst token id difference %.0f\n", bs, worst_body);
		else
			printf("batch %d: worst error served=%.9g row=%.9g | distance to request 0 token b: %.9g\n",
			       bs, worst_body, worst_row, as_req0);
	}
	printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
	return failures ? 1 : 0;
}
