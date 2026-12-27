/*
 * GPU Packet Processing - When a connection was opened, for the GPU
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * SYN, FIN and RST go to the CPU, so the GPU does not see that a client uses a port again.
 * The CPU notes it here before it answers the SYN, which is before any data can follow.
 * A note may give way to one of another connection: the GPU then finds none, never a
 * wrong one.
 */

#ifndef GAZSI_CONN_OPENS_H
#define GAZSI_CONN_OPENS_H

#include <stdint.h>

#define CONN_OPENS 4096

/* Addresses and ports as in the packet, sequence number in host order */
struct conn_open {
	uint64_t key;    /* client address and both ports, 0 while the note changes */
	uint64_t start;  /* server address and the first sequence number of the client */
	uint32_t closed;
} __attribute__((aligned(32)));

#ifdef __CUDACC__
__host__ __device__
#endif
static inline uint64_t conn_open_key(uint32_t src_addr, uint16_t src_port, uint16_t dst_port)
{
	return (uint64_t)src_addr << 32 | (uint32_t)src_port << 16 | dst_port;
}

#ifdef __CUDACC__
__host__ __device__
#endif
static inline struct conn_open *conn_open_note(struct conn_open *notes, uint64_t key)
{
	return &notes[key * 0x9E3779B97F4A7C15ull >> 52];
}

static inline void conn_opened(struct conn_open *notes, uint64_t key, uint32_t dst_addr, uint32_t first_seq)
{
	struct conn_open *n = conn_open_note(notes, key);
	uint64_t start = (uint64_t)dst_addr << 32 | first_seq;

	if (n->key == key && n->start == start && !n->closed)
		return; /* a repeated SYN */
	__atomic_store_n(&n->key, 0, __ATOMIC_RELEASE);
	__atomic_store_n(&n->start, start, __ATOMIC_RELEASE);
	__atomic_store_n(&n->closed, 0, __ATOMIC_RELEASE);
	__atomic_store_n(&n->key, key, __ATOMIC_RELEASE);
}

static inline void conn_closed(struct conn_open *notes, uint64_t key, uint32_t dst_addr)
{
	struct conn_open *n = conn_open_note(notes, key);

	if (n->key == key && n->start >> 32 == dst_addr)
		__atomic_store_n(&n->closed, 1, __ATOMIC_RELEASE);
}

#endif /* GAZSI_CONN_OPENS_H */
