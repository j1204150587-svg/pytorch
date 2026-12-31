#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67clip-PpGob1
test "$(cat ../q67update2-G98ijy/collect.status)" = 0
test -s ../q67update2-G98ijy/records.tgz
test "$(cat setup.status)" = 0
test ! -e STOP
test ! -e watch.pid
date -Is
npu-smi info -m
for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
if fuser -v /dev/davinci6 /dev/davinci7;then exit 42;fi
docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
sha256sum --quiet -c local.sha256 frozen.sha256 experiment.sha256
nohup python3 -B watch.py </dev/null >watch.out 2>&1 &
echo $! >watch.pid
trap 'date -Is >watch.done' EXIT
for n in obs1 obs2;do
  test ! -e STOP
  bash batch_addr.sh "$n:upd:inspect"
  python3 -I -B -X utf8 check.py "$n"
  python3 -I -B -X utf8 check.py "$n" --check
  python3 -B verify_update.py "$n"
done
python3 -B verify_update.py obs1 obs2
sha256sum --quiet -c local.sha256 frozen.sha256 experiment.sha256
date -Is
