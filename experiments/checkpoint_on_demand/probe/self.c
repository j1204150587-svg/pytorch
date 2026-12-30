// Per-thread userspace only. A single group read avoids scaling multiplexed events.
#define _GNU_SOURCE
#include <errno.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { N = 6 };
static const uint64_t cfg[N] = { 0x11, 0x08, 0x23, 0x24, 0x01, 0x03 };
static int fds[N], count;
static pid_t owner;
static uint64_t ns(clockid_t clock) {
    struct timespec ts;
    clock_gettime(clock, &ts);
    return (uint64_t)ts.tv_sec*1000000000ull + ts.tv_nsec;
}
void close_group(void) {
    while (count) close(fds[--count]);
}
int open_group(void) {
    if (count) return EEXIST;
    owner = gettid();
    for (int i=0; i<N; ++i) {
        struct perf_event_attr a;
        memset(&a,0,sizeof(a));
        a.type=PERF_TYPE_RAW;
        a.size=sizeof(a);
        a.config=cfg[i];
        a.exclude_kernel=1;
        a.exclude_hv=1;
        a.disabled=(i==0);
        a.read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
        int fd=syscall(__NR_perf_event_open, &a, 0, -1, i ? fds[0] : -1, PERF_FLAG_FD_CLOEXEC);
        if (fd<0) { int err=errno; close_group(); return err; }
        fds[count++]=fd;
    }
    if (ioctl(fds[0],PERF_EVENT_IOC_ENABLE,PERF_IOC_FLAG_GROUP)) {
        int err=errno; close_group(); return err;
    }
    return 0;
}
int snapshot(uint64_t *p) {
    if (count!=N || gettid()!=owner) return EPERM;
    struct rusage usage;
    p[0]=ns(CLOCK_REALTIME);
    p[1]=ns(CLOCK_MONOTONIC);
    p[2]=ns(CLOCK_THREAD_CPUTIME_ID);
    p[3]=sched_getcpu();
    if (getrusage(RUSAGE_THREAD,&usage)) return errno;
    p[4]=usage.ru_nvcsw;
    p[5]=usage.ru_nivcsw;
    const ssize_t n=(3+N)*sizeof(*p);
    if (read(fds[0],p+6,n)!=n || p[6]!=N) return EIO;
    p[9+N]=ns(CLOCK_REALTIME);
    return 0;
}
