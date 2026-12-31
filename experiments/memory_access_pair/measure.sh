#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67memlink-h6OgZd
test "$(cat setup.status)" = 0
test ! -e watch.pid
test ! -e STOP
test ! -e watch.done
test "$(cat ../q67private-zbLPLg/finish.status)" = 0
test "$(cat ../q67prefix-naclyq/finish.status)" = 0
test -s ../q67private-zbLPLg/archives.sha256
test -s ../q67prefix-naclyq/archives.sha256
sha256sum --quiet -c local.sha256 scratch.sha256 memlink/source.sha256 frozen.sha256
date -Is
docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
npu-smi info -m
for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
if fuser -v /dev/davinci6 /dev/davinci7; then exit 42;fi
nohup python3 -B watch.py </dev/null >watch.out 2>&1 &
echo $! >watch.pid
date -Is
bash memlink/sample.sh ab
python3 -B memlink/verify_mem.py ab --check
sha256sum --quiet -c local.sha256 scratch.sha256 memlink/source.sha256 frozen.sha256
date -Is
