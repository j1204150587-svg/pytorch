#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67update2-G98ijy
test ! -e STOP
test ! -e run.sh
sha256sum --quiet -c local.sha256
s=../q67first-Hp44hv
(
 cd "$s"
 echo '2b0a452f5cf218d3b33c7d28b08418a704c9896b4698c27d804d132fb8c720de  scratch.sha256
c71e1bdc846e838b232d74497d53608ce751ca36eb6f3ea1fe3ad24c78ebfd8f  protocol.sha256
9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420  frozen.sha256'|sha256sum -c -
 sha256sum --quiet -c scratch.sha256 protocol.sha256
)
cp -a "$s"/{run.sh,launch.sh,batch_addr.sh,wait_idle.sh,affinity.sh,workload,frozen.sha256,watch.py,addr_pkg,compare.py,verify.py} .
mkdir overlay
cp "$s"/overlay/sitecustomize.py overlay/
cp ../q67pool-pDsJbp/overlay/checkpoint_progress.py overlay/
for d in five deps weights;do ln -s ../qmoe67-next-WHmUvS/"$d" .;done
sha256sum --quiet -c frozen.sha256
echo '48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd  overlay/checkpoint_progress.py
d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75  addr_pkg/torch_npu/lib/libtorch_npu.so'|sha256sum -c -
sha256sum *.sh *.py local.sha256 probe/*.py overlay/*py plan.md addr_pkg/torch_npu/lib/libtorch_npu.so >experiment.sha256
sha256sum --quiet -c experiment.sha256
sha256sum experiment.sha256 local.sha256 frozen.sha256
date -Is
