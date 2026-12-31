#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67capacity-y693CQ
test ! -e STOP
test ! -e run.sh
test ! -e health.csv
sha256sum --quiet -c experiment.sha256
s=../q67retire-ldCZkG
(
 cd "$s"
 test "$(cat finish.status)" = 0
 echo '16b84a9e6f1e9631c47ff9d856a7a97d08b563041a74cb859c08c41bf90ac05a  archives.sha256'|sha256sum -c -
 sha256sum --quiet -c local.sha256 scratch.sha256 protocol.sha256 frozen.sha256
)
cp -a "$s"/{run.sh,launch.sh,batch_addr.sh,wait_idle.sh,affinity.sh,workload,frozen.sha256,watch.py,addr_pkg,overlay,variant-scb.sh,five,deps,weights} .
sha256sum *.sh probe/sitecustomize.py overlay/*.py watch.py addr_pkg/torch_npu/lib/libtorch_npu.so >scratch.sha256
sha256sum --quiet -c scratch.sha256 frozen.sha256
date -Is
python3 -B watch.py >watch.out 2>&1 &
monitor=$!
trap 'date -Is >watch.done;wait "$monitor" || true' EXIT
for name in cap1 cap2;do
  kill -0 "$monitor"
  bash batch_addr.sh "$name:cap:short"
  test "$(grep -c 'NPU_STAGE_HIT device=1' "$name.log")" = 14
  for rank in 0 1;do
    test "$(wc -l <"$name/capacity$rank.jsonl")" = 14
  done
done
sha256sum --quiet -c scratch.sha256 frozen.sha256 experiment.sha256
date -Is
