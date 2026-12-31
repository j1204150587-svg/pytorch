#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67sibling-vJxzp7
test ! -e records.tgz
test -s watch.done
test -s collect.status
sha256sum --quiet -c local.sha256 experiment.sha256 frozen.sha256
{
 date -Is
 npu-smi info -m
 for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
 if fuser -v /dev/davinci6 /dev/davinci7;then echo DEVICE_BUSY;fi
 docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
 sha256sum -c local.sha256 frozen.sha256 experiment.sha256
} >final.log 2>&1
test "$(grep -c 'No process in device' final.log)" = 2
if grep -q DEVICE_BUSY final.log;then exit 45;fi
shopt -s nullglob
files=(local.sha256 experiment.sha256 frozen.sha256 *.sh *.py probe/*.py overlay/*.py workload/*.py workload/configs/*.json *.md *.exit *.wait *.out *.before *.devices *.after *.log *.status health.csv watch.done obs*/rank00[01]/*.json)
# Never hash a redirection target that is currently open for writing.
obsfiles=()
for f in "${files[@]}";do
    case "$f" in close.out|close.status) continue;; esac
    obsfiles+=("$f")
done
files=("${obsfiles[@]}")
sha256sum "${files[@]}" >records.sha256
tar -czf records.tgz records.sha256 "${files[@]}"
sha256sum records.tgz records.sha256
date -Is
