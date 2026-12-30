// CPU-only diagnostic. Variant B uses the unmodified production candidate.
// Variant A goes straight to the same futex after the first registration.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>
#include <sched.h>
#include <ctime>
#include "RecordGate.h"
#include "FutexOnly.h"

static void pin(int id) {
    cpu_set_t s;
    CPU_ZERO(&s); CPU_SET(id,&s);
    if (sched_setaffinity(0,sizeof(s),&s)) std::abort();
}
static uint64_t stamp(clockid_t c=CLOCK_MONOTONIC) {
    timespec t{};
    if (clock_gettime(c,&t)) std::abort();
    return uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec;
}
struct Trial {uint64_t requested,start,notify,returned,cpu; int paths[3];};
template<typename List> void run(int block, char mode, int usec, int n) {
    std::array<Trial, 1000> data{};
    assert(n<=int(data.size()));
    std::mutex m;
    List gate;
    std::atomic<int> submitted{-1};
    int done=-1;
    auto other=std::thread([&] {
        pin(248);
        for(int i=0;i<n;++i) {
            while (submitted.load(std::memory_order_acquire)<i)
                std::this_thread::yield();
            if (usec>=1000)
                std::this_thread::sleep_for(std::chrono::microseconds(usec));
            else {
                const uint64_t until = stamp()+1000*uint64_t(usec);
                while(stamp()<until) asm volatile("" ::: "memory");
            }
            std::lock_guard<std::mutex> g(m);
            done=i;
            data[i].notify=stamp();
            gate.wake(&done);
        }
    });
    for(int i=0;i<n;++i){
        std::unique_lock<std::mutex> g(m);
        auto& row=data[i];
        row.requested=usec;
        auto t=stamp(CLOCK_THREAD_CPUTIME_ID);
        row.start=stamp();
        submitted.store(i,std::memory_order_release);
        while(done!=i)++row.paths[gate.sleep(g,&done)];
        row.returned=stamp();
        row.cpu=stamp(CLOCK_THREAD_CPUTIME_ID)-t;
    }
    other.join();
    for(int i=0;i<n;++i) {
        const auto& r=data[i];
        assert(r.start<=r.notify && r.notify<=r.returned);
        printf("%d,%c,%d,%d,%llu,%llu,%llu,%d,%d,%d\n",block,mode,usec,i,
               (unsigned long long)(r.notify-r.start),(unsigned long long)(r.returned-r.notify),
               (unsigned long long)r.cpu,r.paths[0],r.paths[1],r.paths[2]);
    }
}
int main() {
    if (!c10_npu::record_gate::enabled()) return 5;
    pin(242);
    puts("block,mode,delay_us,index,observed_ns,notify_to_return_ns,cpu_ns,monitor,wake,recheck");
    for(int block=0;block<4;++block)
        for(int us:{5,20,250,200000}) {
            const int n=us==200000?3:1000;
            for (auto k=0;k<2;++k) {
                if((block+k)%2) run<c10_npu::record_gate::List>(block,'B',us,n);
                else run<c10_npu::futex_only::List>(block,'A',us,n);
            }
        }
}
