/*
 * GPU Packet Processing - Requests in more than one TCP segment
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * A client may send the head and the body of a request separately, or cut them anywhere.
 * What has arrived waits here, in device memory, and takes no ring slot until the request
 * is complete. RSS keeps a connection on one RX queue and every set has one thread, so an
 * entry never has two writers.
 */

#ifndef GAZSI_REQUEST_PARTS_CUH
#define GAZSI_REQUEST_PARTS_CUH

#include "packets.h"
#include "http_post.cuh"

#define PARTS_SETS       32 /* threads that join requests, per RX queue */
#define PARTS_WAYS       8
#define PARTS_TIMEOUT_NS 30000000000ULL
#define PARTS_WINDOW     65535 /* no segment of a live connection is further away than this */

struct request_parts {
	uint32_t src_addr, dst_addr;
	uint16_t src_port, dst_port;
	uint32_t start;   /* sequence number of data[0] */
	uint32_t ack;     /* as in the first segment, network order */
	uint32_t first;   /* first sequence number of the connection, 0 if not known */
	int len;          /* bytes of data in hand, 0 when the entry is free */
	uint64_t last_ns; /* when data last grew */
	char data[POST_REQUEST_MAX + 1];
};

static __device__ int tcp_payload_len(const struct eth_ip_tcp_hdr *hdr)
{
	return (int)BYTE_SWAP16(hdr->l3_hdr.total_length) - (int)sizeof(struct ipv4_hdr)
		- (hdr->l4_hdr.dt_off >> 4) * 4;
}

static __device__ uint32_t parts_set(const struct eth_ip_tcp_hdr *hdr)
{
	uint32_t ports = (uint32_t)hdr->l4_hdr.src_port << 16 | hdr->l4_hdr.dst_port;

	return ((hdr->l3_hdr.src_addr * 31 + hdr->l3_hdr.dst_addr) ^ ports) * 0x9E3779B1u >> 27;
}

/* Can a request start with these bytes? There may be fewer than the method has */
static __device__ bool parts_is_start(const char *p, int len)
{
	const char *want = *p == 'G' ? "GET /" : "POST /";

	for (int i = 0; want[i] && i < len; i++)
		if (p[i] != want[i])
			return false;
	return true;
}

/*
 * Has the request line arrived? Without it this may be the middle of a request whose
 * beginning was lost, so nothing may be acknowledged and the entry may be replaced.
 */
static __device__ bool parts_is_sure(const struct request_parts *e)
{
	const char *want = " HTTP/1.", *p = e->data;
	int n = 0;

	while (n < e->len && p[n] != '\r')
		n++;
	if (n == e->len || n < 9)
		return false;
	for (int i = 0; i < 8; i++)
		if (p[n - 9 + i] != want[i])
			return false;
	return true;
}

/* The common case of a complete GET, without a search */
static __device__ bool parts_get_ends(const uint8_t *p, int len)
{
	return len >= 4 && p[len - 4] == '\r' && p[len - 3] == '\n' && p[len - 2] == '\r' && p[len - 1] == '\n';
}

/* Is there enough to answer, be it with a refusal? */
static __device__ bool parts_ready(const struct request_parts *e)
{
	const char *p = e->data, *end = p + e->len;

	while (p + 4 <= end && !(p[0] == '\r' && p[1] == '\n' && p[2] == '\r' && p[3] == '\n'))
		p++;
	if (p + 4 > end)
		return e->len >= POST_REQUEST_MAX;
	if (e->data[0] == 'G')
		return true;
	int length = post_content_length(e->data, p + 2);
	return length < 0 || p + 4 - e->data + length > POST_REQUEST_MAX || end - (p + 4) >= length;
}

/*
 * Add a segment to the request it belongs to. Only bytes that follow those in hand are
 * taken: *added is their number, 0 for a repeated segment or one after a gap. Returns the
 * entry of the connection, or nullptr when it has none and the segment is not a start, or
 * when there is no room. The segment must not be acknowledged then. first is what the CPU
 * noted at the SYN of the connection, or 0.
 */
static __device__ struct request_parts *parts_add(struct request_parts *set, const struct eth_ip_tcp_hdr *hdr,
						  const char *payload, int len, uint32_t first, uint64_t now, int *added)
{
	uint32_t seq = BYTE_SWAP32(hdr->l4_hdr.sent_seq);
	struct request_parts *e = nullptr, *room = nullptr;
	int at = 0;

	*added = 0;
	for (int i = 0; i < PARTS_WAYS; i++) {
		struct request_parts *p = &set[i];
		if (p->len > 0 && now - p->last_ns > PARTS_TIMEOUT_NS)
			p->len = 0;
		if (p->len == 0)
			room = p;
		else if (p->src_addr == hdr->l3_hdr.src_addr && p->dst_addr == hdr->l3_hdr.dst_addr &&
			 p->src_port == hdr->l4_hdr.src_port && p->dst_port == hdr->l4_hdr.dst_port)
			e = p;
	}
	/* Left by an earlier connection of the same client port: nothing of it may be used */
	if (e && first && ((e->first && e->first != first) || (seq == first && (int)(seq - e->start) > 0))) {
		e->len = 0;
		room = e;
		e = nullptr;
	}
	if (e) {
		at = (int)(seq - e->start);
		bool apart = at < 0 || at > e->len; /* an old segment, or one after a gap */
		/*
		 * The entry gives way to a new request when the client has seen an answer
		 * since, when this is another connection, or when it may not be a request.
		 * A plain-text prompt that is itself a complete HTTP request looks the same
		 * when it is sent apart from its head: it is taken for a request.
		 */
		if (parts_is_start(payload, len) &&
		    (at > PARTS_WINDOW || at < -PARTS_WINDOW || (at > 0 && hdr->l4_hdr.recv_ack != e->ack) ||
		     (apart && !parts_is_sure(e)))) {
			e->len = at = 0;
			e->start = seq;
			e->ack = hdr->l4_hdr.recv_ack;
			e->first = first;
		} else if (apart) {
			return e;
		}
	} else {
		if (!room || !parts_is_start(payload, len))
			return nullptr;
		e = room;
		e->src_addr = hdr->l3_hdr.src_addr;
		e->dst_addr = hdr->l3_hdr.dst_addr;
		e->src_port = hdr->l4_hdr.src_port;
		e->dst_port = hdr->l4_hdr.dst_port;
		e->start = seq;
		e->ack = hdr->l4_hdr.recv_ack;
		e->first = first;
	}

	int end = at + len < POST_REQUEST_MAX ? at + len : POST_REQUEST_MAX;
	if (end <= e->len)
		return e;
	for (int i = e->len; i < end; i++)
		e->data[i] = payload[i - at];
	*added = end - e->len;
	e->len = end;
	e->last_ns = now;
	return e;
}

#endif /* GAZSI_REQUEST_PARTS_CUH */
