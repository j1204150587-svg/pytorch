#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67memlink-h6OgZd
exec 4<batch_addr.sh
flock -n 4
test ! -e STOP
test ! -e watch.done
test ! -e archives.sha256
test "$(cat setup.status)" = 0
test "$(cat measure.status)" = 0
if test -e additional.out;then test "$(cat additional.status)" = 0;fi
sha256sum --quiet -c local.sha256 scratch.sha256 memlink/source.sha256 frozen.sha256
python3 -B pack_memlink.py --dry-run --strict
date -Is >watch.done
sleep 6
{
 date -Is
 npu-smi info -m
 for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
 if fuser -v /dev/davinci6 /dev/davinci7;then echo DEVICE_BUSY;fi
 docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
 sha256sum -c local.sha256 scratch.sha256 memlink/source.sha256 frozen.sha256
 sha256sum overlay/checkpoint_scratch.py addr_pkg/torch_npu/lib/libtorch_npu.so
 date -Is
} >refs/final_check.log 2>&1
if grep -q DEVICE_BUSY refs/final_check.log;then exit 44;fi
test "$(grep -c 'No process in device' refs/final_check.log)" = 2
python3 -B pack_memlink.py --strict >pack.out
sha256sum -c archives.sha256
sha256sum archives.sha256
cat pack.out
date -Is
