#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67memlink-h6OgZd
s=../q67private-zbLPLg
test ! -e STOP
test ! -e run.sh
test ! -e memlink/source.sha256
sha256sum --quiet -c local.sha256
(
 cd "$s"
 echo 'e6ff20721e2aec5b019f3bd7dbbdd268a44495d857b1f902ceda5f44b43a14b2  scratch.sha256
15d0f4a9d93a6b043dfc1da394ce12e6514c023adf952e163de1e1c6f89f8a0a  protocol.sha256
20fa5ed387ade798111fc16318f6ec854ca7835538c58e9d37fa052a59ce0b22  confirm/input.sha256
c041839afab19bc3ab7f1810e3a68b3abee9438291f48f9c8dad8181641c5cd9  audit_scratch.json'|sha256sum -c -
 sha256sum --quiet -c scratch.sha256 protocol.sha256 frozen.sha256 confirm/input.sha256
 test "$(cat guard.status)" = 0
 test "$(cat audit.status)" = 0
)
mkdir refs overlay
cp -a "$s"/{run.sh,launch.sh,batch_addr.sh,wait_idle.sh,affinity.sh,workload,frozen.sha256,verify.py,compare.py,watch.py,interval_health.py,addr_pkg,variant-sca.sh,variant-scb.sh,variant-scp.sh} .
cp "$s"/overlay/{sitecustomize.py,checkpoint_scratch.py} overlay/
cp "$s"/{audit_scratch.json,guard.status,audit.status,hits.csv,numeric.csv} refs/
sed "s/q67private-zbLPLg/$(basename "$PWD")/" "$s"/store_profiles_addr.py >store_profiles_addr.py
for d in five deps weights;do ln -s ../qmoe67-next-WHmUvS/"$d" .;done
sha256sum --quiet -c frozen.sha256
sha256sum variant-ml{a,b,p}.sh memlink/*.py memlink/sample.sh >memlink/source.sha256
sha256sum *.sh *.py overlay/*.py local.sha256 memlink/source.sha256 addr_pkg/torch_npu/lib/libtorch_npu.so >scratch.sha256
sha256sum --quiet -c scratch.sha256 memlink/source.sha256
python3 -B memlink/verify_mem.py ab --preflight
python3 -B memlink/verify_mem.py bp --preflight
sha256sum memlink/source.sha256 scratch.sha256 frozen.sha256
date -Is
df -h .
