#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67asym-eispXl
test ! -e STOP
test ! -e slot1.exit
test "$(cat setup.status)" = 0
test "$(cat ../q67capacity-y693CQ/measure.status)" = 0
test -s ../q67capacity-y693CQ/watch.done
echo "4697f6f938fed1754bb83255095062b7255b1cb004de2c67b8d51f035ec9c813  ../q67capacity-y693CQ/records.tgz" | sha256sum --quiet -c -
sha256sum --quiet -c pinned.sha256 local.sha256 frozen.sha256
date -Is
cat /proc/loadavg
docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
npu-smi info -m
for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
if fuser -v /dev/davinci6 /dev/davinci7;then exit 42;fi
bash slot_wait.sh slot1 2 base inspect >slot1.wait 2>&1
python3 -B probe/review.py slot1 >slot1.review.json
cat /proc/loadavg
sha256sum --quiet -c pinned.sha256 local.sha256 frozen.sha256
date -Is
head -30 slot1.review.json
