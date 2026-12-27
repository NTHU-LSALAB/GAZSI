/*
 * GPU Packet Processing - Device-Resident Preprocessing and Result Assembly
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>

#include "gpu_pipeline.h"

/* ------------------------------------------------------------------ */
/* Descriptor validation                                              */
/* ------------------------------------------------------------------ */

/*
 * Batch descriptors live in host-mapped memory, so a host-side bug could
 * present indices or extents that do not address the payload plane. Every
 * kernel validates a descriptor BEFORE dereferencing it.
 *
 * All comparisons are overflow-safe: req_offset is bounded first, then the
 * length is compared against the remaining space by subtraction, so
 * offset + length is never formed and cannot wrap.
 */
__device__ static inline bool gazsi_item_valid(const struct gazsi_batch_item *it)
{
	if (it->slot_index >= INFERENCE_RING_SIZE)
		return false;
	if (it->record_index >= MAX_RECORDS_PER_SLOT)
		return false;
	if (it->req_offset >= GAZSI_REQUEST_BYTES)
		return false;
	if (it->req_length > (uint32_t)GAZSI_REQUEST_BYTES - it->req_offset)
		return false;
	return true;
}

/*
 * All threads of a block: bring the request text into shared memory. Walking through it is
 * serial, and every byte read from device memory would cost that walk a few hundred cycles.
 */
__device__ static void dev_fetch_text(char *to, const char *from, uint32_t len)
{
	for (uint32_t i = threadIdx.x; i < len && i < GAZSI_TOKENIZE_MAX; i += blockDim.x)
		to[i] = from[i];
	__syncthreads();
}

/* ------------------------------------------------------------------ */
/* Tokenization                                                       */
/* ------------------------------------------------------------------ */

/*
 * Parse the client-tokenized GPT-2 wire form `ids:<id0>,<id1>,...`.
 *
 * Returns -1 when the request is not in pretokenized mode, a positive token
 * count on success, and one EOT token for malformed pretokenized input. The
 * latter keeps TensorRT indexing in bounds while making invalid input
 * deterministic. Rows are already zeroed by the caller.
 */
__host__ __device__ static int gazsi_parse_gpt2_ids(const char *text, uint32_t limit,
						    int64_t *ids, int64_t *mask,
						    int seq_len)
{
	if (limit < 4 || text[0] != 'i' || text[1] != 'd' ||
	    text[2] != 's' || text[3] != ':')
		return -1;

	uint32_t pos = 4;
	int count = 0;
	bool invalid = false;

	while (pos < limit && text[pos] != '\0' && count < seq_len) {
		uint64_t value = 0;
		int digits = 0;
		while (pos < limit && text[pos] >= '0' && text[pos] <= '9') {
			value = value * 10ULL + (uint64_t)(text[pos] - '0');
			if (value >= GAZSI_GPT2_VOCAB_SIZE)
				invalid = true;
			pos++;
			digits++;
		}
		if (digits == 0 || invalid) {
			invalid = true;
			break;
		}

		ids[count] = (int64_t)value;
		mask[count] = 1;
		count++;

		if (pos >= limit || text[pos] == '\0')
			break;
		if (text[pos] != ',') {
			invalid = true;
			break;
		}
		pos++;
		if (pos >= limit || text[pos] == '\0') {
			invalid = true;
			break;
		}
	}

	if (count == 0 || invalid) {
		for (int i = 0; i < count; i++) {
			ids[i] = 0;
			mask[i] = 0;
		}
		ids[0] = GAZSI_GPT2_EOT_ID;
		mask[0] = 1;
		return 1;
	}

	return count;
}

/*
 * Word-boundary tokenizer, device side.
 *
 * Deliberately a byte-for-byte transliteration of the host tokenizer this
 * replaces, including its quirks, because changing the token stream would
 * change model output:
 *   - ' ' is the ONLY separator (tabs and newlines hash into the word)
 *   - the scan stops as soon as token_pos reaches seq_len - 1, mid-text
 *   - an empty request emits exactly [CLS] [SEP]
 *   - unused positions stay 0 in both ids and mask
 *
 * One block per batch element: all threads clear the row and fetch the text,
 * then thread 0 walks the bytes. The walk is inherently serial (rolling hash),
 * but it is at most GAZSI_TOKENIZE_MAX bytes.
 */
__global__ static void gazsi_tokenize_kernel(const struct inference_payload_plane *plane,
					     const struct gazsi_batch_item *items,
					     int batch_size,
					     int64_t *input_ids,
					     int64_t *attention_mask,
					     int32_t *token_counts,
					     int seq_len)
{
	int b = blockIdx.x;
	if (b >= batch_size)
		return;

	int64_t *ids = input_ids + (size_t)b * seq_len;
	int64_t *mask = attention_mask + (size_t)b * seq_len;

	/* Clear the row first — the host tokenizer memset both arrays. */
	for (int i = threadIdx.x; i < seq_len; i += blockDim.x) {
		ids[i] = 0;
		mask[i] = 0;
	}

	const struct gazsi_batch_item it = items[b];
	__shared__ char text[GAZSI_TOKENIZE_MAX];

	if (gazsi_item_valid(&it))
		dev_fetch_text(text, plane->slots[it.slot_index].request + it.req_offset, it.req_length);
	else
		__syncthreads();

	if (threadIdx.x != 0)
		return;

	/*
	 * Malformed descriptor: emit the empty-input token stream rather than
	 * dereference it. The formatter reports the same descriptor as an error,
	 * so the request still gets a well-formed response.
	 */
	if (!gazsi_item_valid(&it)) {
		ids[0] = GAZSI_TOKEN_CLS;
		mask[0] = 1;
		ids[1] = GAZSI_TOKEN_SEP;
		mask[1] = 1;
		token_counts[b] = 2;
		return;
	}

	uint32_t limit = it.req_length;
	if (limit > GAZSI_TOKENIZE_MAX)
		limit = GAZSI_TOKENIZE_MAX;

	int gpt2_count = gazsi_parse_gpt2_ids(text, limit, ids, mask, seq_len);
	if (gpt2_count >= 0) {
		token_counts[b] = gpt2_count;
		return;
	}

	ids[0] = GAZSI_TOKEN_CLS;
	mask[0] = 1;

	if (limit == 0 || text[0] == '\0') {
		ids[1] = GAZSI_TOKEN_SEP;
		mask[1] = 1;
		token_counts[b] = 2;
		return;
	}

	int token_pos = 1;
	uint32_t hash = 0;
	bool in_word = false;

	for (uint32_t i = 0; i < limit && token_pos < seq_len - 1; i++) {
		char c = text[i];
		if (c == '\0')
			break;
		if (c == ' ') {
			if (in_word) {
				ids[token_pos] = GAZSI_TOKEN_BASE + (hash % GAZSI_TOKEN_MODULO);
				mask[token_pos] = 1;
				token_pos++;
				hash = 0;
				in_word = false;
			}
		} else {
			hash = hash * 31u + (uint32_t)(uint8_t)c;
			in_word = true;
		}
	}

	if (in_word && token_pos < seq_len - 1) {
		ids[token_pos] = GAZSI_TOKEN_BASE + (hash % GAZSI_TOKEN_MODULO);
		mask[token_pos] = 1;
		token_pos++;
	}

	ids[token_pos] = GAZSI_TOKEN_SEP;
	mask[token_pos] = 1;
	token_pos++;

	token_counts[b] = token_pos;
}

/* ------------------------------------------------------------------ */
/* Device-side number formatting                                      */
/* ------------------------------------------------------------------ */

__device__ static int dev_put_str(char *dst, const char *src, int max)
{
	int n = 0;
	while (src[n] != '\0' && n < max) {
		dst[n] = src[n];
		n++;
	}
	return n;
}

/* Unsigned decimal, no padding. Returns bytes written. */
__device__ static int dev_put_u64(char *dst, unsigned long long v, int max)
{
	char tmp[24];
	int n = 0;

	if (v == 0) {
		if (max < 1)
			return 0;
		dst[0] = '0';
		return 1;
	}
	while (v > 0 && n < (int)sizeof(tmp)) {
		tmp[n++] = (char)('0' + (v % 10ULL));
		v /= 10ULL;
	}
	if (n > max)
		n = max;
	for (int i = 0; i < n; i++)
		dst[i] = tmp[n - 1 - i];
	return n;
}

__device__ static int dev_put_i64(char *dst, long long v, int max)
{
	int n = 0;
	if (v < 0) {
		if (max < 1)
			return 0;
		dst[n++] = '-';
		return n + dev_put_u64(dst + n, (unsigned long long)(-v), max - n);
	}
	return dev_put_u64(dst, (unsigned long long)v, max);
}

/*
 * Equivalent of printf("%.6f", v).
 *
 * Integer/fraction split in double precision: the fractional scale stays below
 * 1e6 so it is exact, and float->double widening is lossless. Ties round half
 * away from zero rather than glibc's half-to-even; for float inputs an exact
 * tie at the 6th decimal is not representable, so the two agree in practice.
 */
__device__ static int dev_put_f6(char *dst, float value, int max)
{
	int n = 0;

	if (isnan(value)) {
		if (signbit(value) && max > 0)
			dst[n++] = '-';
		return n + dev_put_str(dst + n, "nan", max - n);
	}
	if (isinf(value)) {
		if (value < 0.0f && max > 0)
			dst[n++] = '-';
		return n + dev_put_str(dst + n, "inf", max - n);
	}

	double d = (double)value;
	if (signbit(value)) {
		if (max < 1)
			return 0;
		dst[n++] = '-';
		d = -d;
	}

	unsigned long long ip = (unsigned long long)d;
	double frac = d - (double)ip;
	unsigned long long f6 = (unsigned long long)(frac * 1000000.0 + 0.5);
	if (f6 >= 1000000ULL) {
		f6 -= 1000000ULL;
		ip += 1ULL;
	}

	n += dev_put_u64(dst + n, ip, max - n);
	if (n < max)
		dst[n++] = '.';

	/* Six digits, zero padded */
	for (int div = 100000; div >= 1 && n < max; div /= 10) {
		dst[n++] = (char)('0' + (int)((f6 / (unsigned long long)div) % 10ULL));
	}
	return n;
}

/*
 * A response is the request text and then GAZSI_JSON_PARTS parts, each a fixed text and a
 * number. The first warp writes the request text and the second the parts, one thread each:
 * one thread for it all took 50 us, with nothing else running on the GPU.
 */
#define FORMAT_THREADS 64
#define GAZSI_JSON_PARTS 7
#define GAZSI_JSON_PART_MAX 56

/* The longest a response can be without the request text */
#define GAZSI_JSON_REST_MAX 200

__constant__ static const char json_embedding[GAZSI_JSON_PARTS][24] = {
	"\",\"tokens\":", ",\"embedding_sample\":[", ",", ",", "],\"inference_time_us\":", ",\"batch_size\":", "}"};
/* The text of the token comes after the third */
__constant__ static const char json_next_token[GAZSI_JSON_PARTS][24] = {
	"\",\"tokens\":", ",\"next_token_id\":", ",\"next_token\":\"", "", "\",\"inference_time_us\":", ",\"batch_size\":", "}"};

/*
 * Start of a response: {"input":"<request text>, escaped for JSON, in at most max bytes.
 * Text that does not fit is left out, by whole characters.
 */
__device__ static int dev_put_input(char *dst, const char *req, uint32_t len, int max)
{
	const char *hex = "0123456789abcdef";
	bool cut = len >= GAZSI_TOKENIZE_MAX - 1; /* the most a request keeps: may end inside a character */
	int n = dev_put_str(dst, "{\"input\":\"", max);

	if (len > GAZSI_TOKENIZE_MAX)
		len = GAZSI_TOKENIZE_MAX;
	for (uint32_t i = 0, bytes; i < len && req[i] != '\0'; i += bytes) {
		unsigned char c = (unsigned char)req[i];
		uint32_t whole = c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; /* UTF-8 */
		bool quoted = c == '"' || c == '\\';

		for (bytes = 1; bytes < whole && i + bytes < len && (req[i + bytes] & 0xC0) == 0x80;)
			bytes++;
		if (cut && bytes < whole && i + bytes == len)
			break;
		if (n + (c < 0x20 ? 6 : quoted ? 2 : (int)bytes) > max)
			break;
		if (c < 0x20) {
			n += dev_put_str(dst + n, "\\u00", max - n);
			dst[n++] = hex[c >> 4];
			dst[n++] = hex[c & 15];
			continue;
		}
		if (quoted)
			dst[n++] = '\\';
		dst[n++] = (char)c;
		for (uint32_t k = 1; k < bytes; k++)
			dst[n++] = req[i + k];
	}
	return n;
}

/*
 * All threads: put the parts behind the n bytes that are there, in at most
 * GAZSI_RESPONSE_MAX. A thread copies its own part, if it has one. Returns the new length.
 */
__device__ static int dev_put_parts(char *out, int n, const int *len, int mine, const char *part)
{
	int at = 0;

	for (int i = 0; i < GAZSI_JSON_PARTS; i++) {
		if (i == mine)
			at = n;
		n += len[i];
	}
	if (n > GAZSI_RESPONSE_MAX)
		n = GAZSI_RESPONSE_MAX;
	if (mine >= 0 && mine < GAZSI_JSON_PARTS)
		for (int i = 0; i < len[mine] && at + i < n; i++)
			out[at + i] = part[i];
	if (threadIdx.x == 0)
		out[n] = '\0';
	return n;
}

/* ------------------------------------------------------------------ */
/* Result formatting                                                  */
/* ------------------------------------------------------------------ */

/*
 * Assemble the JSON response body for each batch element, in place, in the
 * device-resident response arena.
 *
 * The same body the kernel TCP baseline writes. "input" repeats the request,
 * escaped for JSON; it alone is shortened when the body would get too long.
 *
 * Each record writes to response[record_index * GAZSI_RESPONSE_STRIDE], a
 * fixed stride, so no record can clobber another record's request text or
 * response — a hazard the single shared buffer used to have.
 */
__global__ static void gazsi_format_kernel(struct inference_ring_buffer *ring,
					   struct inference_payload_plane *plane,
					   const struct gazsi_batch_item *items,
					   int batch_size,
					   const float *d_output,
					   const int32_t *token_counts,
					   int out_stride,
					   long elapsed_us)
{
	int b = blockIdx.x; /* one block for each record */
	if (b >= batch_size)
		return;

	const struct gazsi_batch_item it = items[b];

	/*
	 * A malformed descriptor cannot be used to locate a response buffer at
	 * all, so there is nowhere safe to write. Drop it: the host treats a
	 * zero resp_length as a failed record and TX emits its error body.
	 */
	if (!gazsi_item_valid(&it))
		return;

	struct inference_payload_slot *pay = &plane->slots[it.slot_index];
	__shared__ char req[GAZSI_TOKENIZE_MAX];
	dev_fetch_text(req, pay->request + it.req_offset, it.req_length);

	char *out = pay->response + (size_t)it.record_index * GAZSI_RESPONSE_STRIDE;
	const float *emb = d_output + (size_t)b * out_stride;
	__shared__ char part[GAZSI_JSON_PARTS][GAZSI_JSON_PART_MAX];
	__shared__ int len[GAZSI_JSON_PARTS], input_len;
	const int p = (int)threadIdx.x - FORMAT_THREADS / 2;

	if (p >= 0 && p < GAZSI_JSON_PARTS) {
		int n = dev_put_str(part[p], json_embedding[p], GAZSI_JSON_PART_MAX);

		if (p >= 1 && p <= 3)
			n += dev_put_f6(part[p] + n, emb[p - 1], GAZSI_JSON_PART_MAX - n);
		else if (p < GAZSI_JSON_PARTS - 1)
			n += dev_put_i64(part[p] + n, p == 0 ? token_counts[b] : p == 4 ? elapsed_us : batch_size,
					 GAZSI_JSON_PART_MAX - n);
		len[p] = n;
	} else if (threadIdx.x == 0) {
		input_len = dev_put_input(out, req, it.req_length, GAZSI_RESPONSE_MAX - GAZSI_JSON_REST_MAX);
	}
	__syncthreads();
	int n = dev_put_parts(out, input_len, len, p, p >= 0 && p < GAZSI_JSON_PARTS ? part[p] : nullptr);
	if (threadIdx.x != 0)
		return;

	/* Publish length through the control plane so TX knows the byte count */
	/*
	 * Per-record length is the single source of truth: each thread writes
	 * only its own record's entry, so there is no cross-record aggregate to
	 * race on. Every record of a claimed slot is always in the same batch
	 * (see collect_ready_slots), so TX always finds a valid length.
	 */
	ring->slots[it.slot_index].directory[it.record_index].resp_length = (uint32_t)n;
}

/* GPT-2 LM response: one token ID plus its official tokenizer decode text. */
__global__ static void gazsi_next_token_format_kernel(
					struct inference_ring_buffer *ring,
					struct inference_payload_plane *plane,
					const struct gazsi_batch_item *items,
					int batch_size,
					const int64_t *next_token_ids,
					const int32_t *token_counts,
					const uint32_t *decode_offsets,
					uint32_t decode_vocab_size,
					const char *decode_bytes,
					uint32_t decode_bytes_size,
					long elapsed_us)
{
	int b = blockIdx.x; /* one block for each record */
	if (b >= batch_size)
		return;

	const struct gazsi_batch_item it = items[b];
	if (!gazsi_item_valid(&it))
		return;

	struct inference_payload_slot *pay = &plane->slots[it.slot_index];
	__shared__ char req[GAZSI_TOKENIZE_MAX];
	dev_fetch_text(req, pay->request + it.req_offset, it.req_length);

	char *out = pay->response + (size_t)it.record_index * GAZSI_RESPONSE_STRIDE;
	__shared__ char part[GAZSI_JSON_PARTS][GAZSI_JSON_PART_MAX];
	__shared__ int len[GAZSI_JSON_PARTS], input_len;
	const int p = (int)threadIdx.x - FORMAT_THREADS / 2;
	const char *from = nullptr;

	if (p == 3) {
		/* The table holds the text as it goes into JSON, already escaped */
		const int64_t token_id = next_token_ids[b];

		len[p] = 0;
		if (token_id >= 0 && (uint64_t)token_id < decode_vocab_size) {
			uint32_t begin = decode_offsets[token_id];
			uint32_t end = decode_offsets[token_id + 1];
			if (begin <= end && end <= decode_bytes_size) {
				from = decode_bytes + begin;
				len[p] = (int)(end - begin);
			}
		}
	} else if (p >= 0 && p < GAZSI_JSON_PARTS) {
		int n = dev_put_str(part[p], json_next_token[p], GAZSI_JSON_PART_MAX);

		if (p != 2 && p < GAZSI_JSON_PARTS - 1)
			n += dev_put_i64(part[p] + n, p == 0 ? token_counts[b] : p == 1 ? next_token_ids[b] :
					 p == 4 ? elapsed_us : batch_size, GAZSI_JSON_PART_MAX - n);
		from = part[p];
		len[p] = n;
	}
	__syncthreads();
	if (threadIdx.x == 0) {
		/* A token may be hundreds of bytes: leave exactly the room it needs */
		int max = GAZSI_RESPONSE_MAX;

		for (int i = 0; i < GAZSI_JSON_PARTS; i++)
			max -= len[i];
		input_len = dev_put_input(out, req, it.req_length, max);
	}
	__syncthreads();
	int n = dev_put_parts(out, input_len, len, p, from);
	if (threadIdx.x != 0)
		return;
	ring->slots[it.slot_index].directory[it.record_index].resp_length = (uint32_t)n;
}

/*
 * Fixed status body, for runs without a model. Written from the device, so even
 * here the CPU never touches a payload byte.
 */
__global__ static void gazsi_static_response_kernel(struct inference_ring_buffer *ring,
						    struct inference_payload_plane *plane,
						    const struct gazsi_batch_item *items,
						    int batch_size)
{
	int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= batch_size)
		return;

	const struct gazsi_batch_item it = items[b];

	if (!gazsi_item_valid(&it))
		return;

	struct inference_payload_slot *pay = &plane->slots[it.slot_index];
	const char *req = pay->request + it.req_offset;
	char *out = pay->response + (size_t)it.record_index * GAZSI_RESPONSE_STRIDE;

	const int max = GAZSI_RESPONSE_MAX;
	int n = dev_put_input(out, req, it.req_length, max - GAZSI_JSON_REST_MAX);

	n += dev_put_str(out + n, "\",\"status\":\"packet_only\"}", max - n);

	if (n < GAZSI_RESPONSE_STRIDE)
		out[n] = '\0';

	/*
	 * Per-record length is the single source of truth: each thread writes
	 * only its own record's entry, so there is no cross-record aggregate to
	 * race on. Every record of a claimed slot is always in the same batch
	 * (see collect_ready_slots), so TX always finds a valid length.
	 */
	ring->slots[it.slot_index].directory[it.record_index].resp_length = (uint32_t)n;
}

/* ------------------------------------------------------------------ */
/* Host launch wrappers                                               */
/* ------------------------------------------------------------------ */

extern "C" int gazsi_launch_tokenize(const struct inference_payload_plane *plane,
				     const struct gazsi_batch_item *items,
				     int batch_size,
				     void *d_input_ids,
				     void *d_attention_mask,
				     int32_t *d_token_counts,
				     int seq_len,
				     void *stream)
{
	if (!plane || !items || !d_input_ids || !d_attention_mask || !d_token_counts ||
	    batch_size <= 0 || seq_len < 2)
		return -1;

	int threads = seq_len < 128 ? seq_len : 128;

	gazsi_tokenize_kernel<<<batch_size, threads, 0, (cudaStream_t)stream>>>(
		plane, items, batch_size,
		(int64_t *)d_input_ids, (int64_t *)d_attention_mask,
		d_token_counts, seq_len);

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		fprintf(stderr, "[GPU_PIPE] tokenize launch failed: %s\n", cudaGetErrorString(err));
		return -1;
	}
	return 0;
}

extern "C" int gazsi_launch_format_results(struct inference_ring_buffer *ring,
					   struct inference_payload_plane *plane,
					   const struct gazsi_batch_item *items,
					   int batch_size,
					   const float *d_output,
					   const int32_t *d_token_counts,
					   int embed_dim,
					   int out_stride,
					   long elapsed_us,
					   void *stream)
{
	if (!ring || !plane || !items || !d_output || !d_token_counts ||
	    batch_size <= 0 || out_stride <= 0)
		return -1;

	/*
	 * The response samples emb[0..2]. A model whose output dimension is
	 * smaller than that would make the kernel read past the tensor, so
	 * refuse rather than read out of bounds.
	 */
	if (embed_dim < 3) {
		fprintf(stderr,
			"[GPU_PIPE] embedding_dim %d < 3: response samples 3 components, refusing\n",
			embed_dim);
		return -1;
	}
	if (out_stride < embed_dim) {
		fprintf(stderr, "[GPU_PIPE] out_stride %d < embedding_dim %d\n",
			out_stride, embed_dim);
		return -1;
	}

	gazsi_format_kernel<<<batch_size, FORMAT_THREADS, 0, (cudaStream_t)stream>>>(
		ring, plane, items, batch_size,
		d_output, d_token_counts, out_stride, elapsed_us);

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		fprintf(stderr, "[GPU_PIPE] format launch failed: %s\n", cudaGetErrorString(err));
		return -1;
	}
	return 0;
}

extern "C" int gazsi_launch_format_next_tokens(
					struct inference_ring_buffer *ring,
					struct inference_payload_plane *plane,
					const struct gazsi_batch_item *items,
					int batch_size,
					const int64_t *d_next_token_ids,
					const int32_t *d_token_counts,
					const uint32_t *d_decode_offsets,
					uint32_t decode_vocab_size,
					const char *d_decode_bytes,
					uint32_t decode_bytes_size,
					long elapsed_us,
					void *stream)
{
	if (!ring || !plane || !items || batch_size <= 0 ||
	    !d_next_token_ids || !d_token_counts || !d_decode_offsets ||
	    decode_vocab_size == 0 || !d_decode_bytes || decode_bytes_size == 0)
		return -1;

	gazsi_next_token_format_kernel<<<batch_size, FORMAT_THREADS, 0, (cudaStream_t)stream>>>(
		ring, plane, items, batch_size, d_next_token_ids, d_token_counts,
		d_decode_offsets, decode_vocab_size, d_decode_bytes,
		decode_bytes_size, elapsed_us);

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		fprintf(stderr, "[GPU_PIPE] next-token format launch failed: %s\n",
			cudaGetErrorString(err));
		return -1;
	}
	return 0;
}

extern "C" int gazsi_launch_static_response(struct inference_ring_buffer *ring,
					    struct inference_payload_plane *plane,
					    const struct gazsi_batch_item *items,
					    int batch_size,
					    void *stream)
{
	if (!ring || !plane || !items || batch_size <= 0)
		return -1;

	gazsi_static_response_kernel<<<1, batch_size, 0, (cudaStream_t)stream>>>(
		ring, plane, items, batch_size);

	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess) {
		fprintf(stderr, "[GPU_PIPE] static response launch failed: %s\n",
			cudaGetErrorString(err));
		return -1;
	}
	return 0;
}

extern "C" int gazsi_launch_host_round_trip(void *d_buf, void *h_buf, size_t width, size_t pitch,
					    int rows, void *stream)
{
	if (!d_buf || !h_buf || width == 0 || pitch < width || rows <= 0)
		return -1;

	cudaStream_t s = (cudaStream_t)stream;
	cudaError_t err = cudaMemcpy2DAsync(h_buf, width, d_buf, pitch, width, rows,
					    cudaMemcpyDeviceToHost, s);
	if (err == cudaSuccess)
		err = cudaMemcpy2DAsync(d_buf, pitch, h_buf, width, width, rows,
					cudaMemcpyHostToDevice, s);
	if (err != cudaSuccess) {
		fprintf(stderr, "[GPU_PIPE] host round trip failed: %s\n", cudaGetErrorString(err));
		return -1;
	}
	return 0;
}

/*
 * Host reference tokenizer — test oracle only, never on a request path.
 */
extern "C" int gazsi_reference_tokenize(const char *text, int64_t *input_ids,
					int64_t *attention_mask, int seq_len)
{
	for (int i = 0; i < seq_len; i++) {
		input_ids[i] = 0;
		attention_mask[i] = 0;
	}

	if (text) {
		int gpt2_count = gazsi_parse_gpt2_ids(text, (uint32_t)strlen(text),
						     input_ids, attention_mask, seq_len);
		if (gpt2_count >= 0)
			return gpt2_count;
	}

	input_ids[0] = GAZSI_TOKEN_CLS;
	attention_mask[0] = 1;

	if (!text || text[0] == '\0') {
		input_ids[1] = GAZSI_TOKEN_SEP;
		attention_mask[1] = 1;
		return 2;
	}

	int token_pos = 1;
	uint32_t hash = 0;
	bool in_word = false;

	for (const char *p = text; *p && token_pos < seq_len - 1; p++) {
		if (*p == ' ') {
			if (in_word) {
				input_ids[token_pos] = GAZSI_TOKEN_BASE + (hash % GAZSI_TOKEN_MODULO);
				attention_mask[token_pos] = 1;
				token_pos++;
				hash = 0;
				in_word = false;
			}
		} else {
			hash = hash * 31u + (uint32_t)(uint8_t)*p;
			in_word = true;
		}
	}

	if (in_word && token_pos < seq_len - 1) {
		input_ids[token_pos] = GAZSI_TOKEN_BASE + (hash % GAZSI_TOKEN_MODULO);
		attention_mask[token_pos] = 1;
		token_pos++;
	}

	input_ids[token_pos] = GAZSI_TOKEN_SEP;
	attention_mask[token_pos] = 1;
	token_pos++;

	return token_pos;
}
