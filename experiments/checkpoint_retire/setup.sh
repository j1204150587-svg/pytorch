#!/bin/bash
set -euo pipefail
s=../q67epoch-sGaTc6
test "$(basename "$PWD")" = q67retire-ldCZkG
test "$(cat "$s/finish.status")" = 0
test ! -e STOP
test ! -e run.sh
sha256sum --quiet -c local.sha256
(
 cd "$s"
 sha256sum --quiet -c scratch.sha256 frozen.sha256 protocol.sha256 probe/pmu.sha256
 echo '5f51c28a39ca1cb5f2a7c00ad85ab409066b6d65dedad6932ab217b15d5b6af3  protocol.sha256
434ec4e6be4672a605c667e2bd70c61cde44b5004b1bd3cc23f4bb3b9e60b907  scratch.sha256'|sha256sum -c -
)
mkdir -p refs validation probe
cp -a "$s"/{run.sh,launch.sh,batch_addr.sh,wait_idle.sh,affinity.sh,workload,frozen.sha256,obs,verify.py,compare.py,watch.py,interval_health.py,addr_pkg,guard_launch.sh,guard_wait.sh} .
cp "$s"/overlay/sitecustomize.py overlay/
cp "$s"/dev/guard_run.sh dev/
cp "$s"/validation/{audit.py,common.py} validation/
cp "$s"/probe/{measure.py,self.c,sitecustomize.py} probe/
sed "s/q67epoch-sGaTc6/$(basename "$PWD")/" "$s"/store_profiles_addr.py >store_profiles_addr.py
for d in five deps weights;do ln -s ../qmoe67-next-WHmUvS/"$d" .;done
sha256sum --quiet -c frozen.sha256
echo '09040d6d94e3739ffef30763c009db80c18ae10e5340cdb1347623d0e2c28c71  overlay/checkpoint_scratch.py
d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75  addr_pkg/torch_npu/lib/libtorch_npu.so'|sha256sum -c -
sha256sum *.sh plan.md build.py retire.patch dev/*.py dev/guard_run.sh overlay/*py addr_pkg/torch_npu/lib/libtorch_npu.so >scratch.sha256
sha256sum *.py obs/*.py rescreen/clean.py validation/{audit,common}.py probe/{measure.py,self.c,sitecustomize.py} local.sha256 >protocol.sha256
sha256sum rescreen/clean.py >rescreen/input.sha256
sha256sum --quiet -c scratch.sha256 protocol.sha256 rescreen/input.sha256
sha256sum scratch.sha256 protocol.sha256 rescreen/input.sha256 frozen.sha256
date -Is
df -h .
