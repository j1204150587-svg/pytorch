#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67capacity-y693CQ
test "$(cat measure.status)" = 0
test -s watch.done
test ! -e records.tgz
test ! -e final.log
{
  date -Is
  npu-smi info -m
  for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
  if fuser -v /dev/davinci6 /dev/davinci7;then echo DEVICE_BUSY;fi
  docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
  sha256sum -c scratch.sha256 frozen.sha256 experiment.sha256
} >final.log 2>&1
test "$(grep -c 'No process in device' final.log)" = 2
if grep -q DEVICE_BUSY final.log;then exit 41;fi
files=(plan.md measure.sh close.sh measure.out measure.status watch.done health.csv final.log *.sha256 probe/sitecustomize.py
     run.sh batch_addr.sh launch.sh wait_idle.sh affinity.sh watch.py variant-*.sh overlay/*.py)
for name in cap1 cap2;do
 test "$(cat "$name.exit")" = 0
 files+=("$name".{exit,before,after,devices,wait,log} "$name"/capacity[01].jsonl
       "$name"/rank00[01]/{runtime,metrics,moe_config,deepspeed}.json)
done
sha256sum "${files[@]}" >records.sha256
tar czf records.tgz records.sha256 "${files[@]}"
sha256sum records.tgz records.sha256
