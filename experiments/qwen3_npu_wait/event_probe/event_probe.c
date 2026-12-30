// One TLS sample per checkpoint event synchronization. Never interpose the
// PTA event map, mutex, query, device recording or any dispatch operation.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef int (*sync_fn)(void *);
typedef struct { long long wall, cpu; } stamp;
typedef struct {
    void *event;
    stamp start, call, ret;
    int rank, mark, tid, hits, rc;
} sample;
static __thread sample record;
static __thread sync_fn target;
int aclrtSynchronizeEvent(void *event);

static long long now(clockid_t clk) {
    struct timespec t;
    if (clock_gettime(clk, &t)) abort();
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static stamp read_stamp(void) {
    stamp x;
    x.wall = now(CLOCK_MONOTONIC);
    x.cpu = now(CLOCK_THREAD_CPUTIME_ID);
    return x;
}

// Python imports libtorch_npu with locally scoped dependencies. Resolve
// through its already-loaded DT_NEEDED DSO, without opening a new runtime.
static sync_fn resolve(void) {
    if (target) return target;
    void *handle = dlopen("libascendcl.so", RTLD_NOLOAD | RTLD_LAZY);
    sync_fn f = handle ? (sync_fn)dlsym(handle, "aclrtSynchronizeEvent") : NULL;
    if (handle) dlclose(handle);
    if (!f || f == aclrtSynchronizeEvent) {
        fprintf(stderr, "Q67_PROBE_ERROR missing real aclrtSynchronizeEvent\n");
        abort();
    }
    target = f;
    return f;
}

int aclrtSynchronizeEvent(void *event) {
    int saved = errno;
    sync_fn real = resolve();
    if (!record.event || record.event != event) {
        errno = saved;
        return real(event);
    }
    ++record.hits;
    record.call = read_stamp();
    errno = saved;
    int rc = real(event);
    saved = errno;
    record.ret = read_stamp();
    record.rc = rc;
    errno = saved;
    return rc;
}

int q67_enter(void *event, int rank, int mark) {
    if (!event || record.event) return -1;
    resolve();
    record = (sample){.event=event, .rank=rank, .mark=mark, .tid=(int)syscall(SYS_gettid)};
    record.start = read_stamp();
    return 0;
}

void q67_leave(int failed) {
    stamp end = read_stamp();
    sample s = record;
    record.event = NULL;
    char msg[512];
    int n = snprintf(msg, sizeof(msg),
        "Q67_SYNC %d %d %d %d %d %d %lld %lld %lld %lld %lld %lld %lld %lld\n",
        s.rank, s.tid, s.mark, s.hits, s.rc, failed,
        s.start.wall, s.call.wall, s.ret.wall, end.wall,
        s.start.cpu, s.call.cpu, s.ret.cpu, end.cpu);
    if (n <= 0 || n >= (int)sizeof(msg) || write(2, msg, (size_t)n) != n) abort();
}
