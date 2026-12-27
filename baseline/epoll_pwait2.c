/* VMA and XLIO intercept epoll_pwait() but not epoll_pwait2(). Without this the
 * batching baseline would wait in the kernel and never see a bypassed socket.
 * Preload it in front of the library. Timeouts round up to whole milliseconds,
 * which is exact for the 0 and 100 ms the baseline uses with --batch-wait-us 0. */
#define _GNU_SOURCE
#include <sys/epoll.h>

int epoll_pwait2(int fd, struct epoll_event *events, int max_events,
		 const struct timespec *timeout, const sigset_t *mask)
{
	int ms = timeout ? (int)(timeout->tv_sec * 1000 + (timeout->tv_nsec + 999999) / 1000000) : -1;

	return epoll_pwait(fd, events, max_events, ms, mask);
}
