#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67asym-eispXl
test "$(cat start.status)" = 0
test ! -e STOP
test ! -e results.tgz
sha256sum --quiet -c local.sha256 pinned.sha256 frozen.sha256
python3 -B probe/review.py slot1 |cmp - slot1.review.json
{
  date -Is
  npu-smi info -m
  for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
  if fuser -v /dev/davinci6 /dev/davinci7;then echo DEVICE_BUSY;fi
  docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
} >final_check.log 2>&1
test "$(grep -c 'No process in device' final_check.log)" = 2
if grep -q DEVICE_BUSY final_check.log;then exit 44;fi
files=(local.sha256 pinned.sha256 frozen.sha256 *.sh probe/*.py probe/*.md final_check.log slot1.* slot1/{info0.json,info1.json,time0.csv,time1.csv} setup.out setup.status start.out start.status)
sha256sum "${files[@]}" >results.sha256
tar -czf results.tgz results.sha256 "${files[@]}"
sha256sum results.tgz results.sha256
date -Is
