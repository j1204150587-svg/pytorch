#!/bin/bash
set -euo pipefail
test ! -e STOP
test ! -e probe/pmu.sha256
test "$(cat sample.status)" = 0
kill -0 "$(cat watch.pid)"
sha256sum -c scratch.sha256 protocol.sha256 frozen.sha256
for ev in cpu_cycles inst_retired stall_frontend stall_backend l1i_cache_refill l1d_cache_refill; do
    echo "$ev" "$(cat /sys/bus/event_source/devices/armv8_pmuv3_0/events/$ev)"
done >refs/events.log
docker exec -w "/job/$(basename "$PWD")" jd-hstu-infra-card89-20261211 gcc -std=c11 -O2 -Wall -fPIC -shared probe/self.c -o probe/self.so
sha256sum plan.md pmu.sh cpu.py probe/{self.c,self.so,measure.py,sitecustomize.py} >probe/pmu.sha256
date -Is
for leg in m1s m1u m2u m2s;do
    sha256sum -c probe/pmu.sha256
    bash batch_addr.sh "$leg:sc${leg: -1}:inspect"
    test "$(grep -o SCRATCH_COUNTERS "$leg.log" |wc -l)" = 2
done
python3 -B cpu.py
sha256sum -c scratch.sha256 protocol.sha256 frozen.sha256
date -Is
