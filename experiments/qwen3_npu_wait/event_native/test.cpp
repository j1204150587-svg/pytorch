#include "RecordGate.h"
#include <cstdio>
#include <cassert>
#include <array>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>
using namespace c10_npu::record_gate;
int main() {
    assert(enabled());
    std::mutex lock;
    List l;
    std::atomic<int> entered{0};
    int pending[4]={2,2,2,2}, complete[4]={0};
    int counts[3]={0,0,0};
    for(int round=0;round<100;++round) {
        std::vector<std::thread> threads;
        entered=0;
        for (int k=0;k<4;++k) {pending[k]=2; complete[k]=0;}
        for(int i=0;i<8;++i)
            threads.emplace_back([&,k=i%4] {
                std::unique_lock<std::mutex> g(lock);
                ++entered;
                while(pending[k]) {
                    auto rc=l.sleep(g,&pending[k]);
                    ++counts[rc];
                }
                ++complete[k];
            });
        while (entered<8) std::this_thread::yield();
        if (round==0) std::this_thread::sleep_for(std::chrono::milliseconds(25));
        for (int j=0;j<4;++j) {
            std::lock_guard<std::mutex> g(lock);
            --pending[j];
            l.wake(&pending[j]); // spurious
        }
        {
            std::lock_guard<std::mutex> g(lock);
            for(int k=0;k<4;++k) assert(!complete[k]);
            pending[0]=0;
            l.wake(&pending[0]);
            pending[0]=1; // immediate re-record before lock release
            pending[2]=0;
            l.wake(&pending[2]);
        }
        for (;;) {
            std::unique_lock<std::mutex> g(lock);
            if (complete[2]==2) break;
            g.unlock();
            std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> g(lock);
            assert(!complete[0] && !complete[1] && !complete[3]);
            for (auto& p:pending) p=0;
            l.wake(nullptr,true);
        }
        for(auto& t:threads)t.join();
        for(auto c:complete)assert(c==2);
    }
    printf("PASS 800 waits. monitor %d wake %d retry %d\n",counts[0],counts[1],counts[2]);
}
