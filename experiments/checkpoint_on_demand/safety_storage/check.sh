#!/usr/bin/env bash
# From the frozen demand runner root. Prefix is optional and must be unused.
set -euo pipefail
prefix=${1:-storage}
[[ $prefix =~ ^[A-Za-z0-9_-]+$ && $# -le 1 ]]
test ! -e STOP
test ! -e safety_storage/STOP
sha256sum -c safety_storage/test.sha256
for group in c e; do
    name=$prefix$group
    output=safety_storage/$name
    for suffix in wait before log devices after exit; do test ! -e "$output.$suffix"; done
done
date -Is
npu-smi info -m
for chip in 0 1; do npu-smi info -t proc-mem -i 3 -c "$chip"; done
command -v fuser
if fuser -v /dev/davinci6 /dev/davinci7; then exit 41; fi
docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
for group in c e; do
    test ! -e STOP
    test ! -e safety_storage/STOP
    name=$prefix$group
    output=safety_storage/$name
    sha256sum -c safety_storage/test.sha256
    sha256sum -c dm.sha256
    bash safety_storage/wait.sh "$name" 2 "dm$group" audit > "$output.wait" 2>&1
    test "$(cat "$output.exit")" = 0
    grep STORAGE_GUARD_OK "$output.log"
    python3 -B - "$output" "$group" <<'PY'
from pathlib import Path
import sys
from verify import device_summary
base, group = sys.argv[1:]
d = device_summary(Path(base + ".devices"))
print(base, d)
if not d["sampling_complete"] or d["external_pids_sampled"]:
    raise RuntimeError("missing or nonexclusive device samples")
text = Path(base + ".log").read_text()
for rank in (0, 1):
    if text.count(f"STORAGE_GUARD_OK rank={rank} demand={int(group == 'e')}") != 1:
        raise RuntimeError("unexpected rank status")
PY
done
echo STORAGE_TWO_RANK_OK
date -Is
