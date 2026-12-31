#!/bin/bash
set -euo pipefail
test ! -e STOP
test "$(cat setup.status)" = 0
test "$(cat ../q67epoch-sGaTc6/finish.status)" = 0
test ! -e watch.pid
sha256sum -c scratch.sha256 frozen.sha256
date -Is
docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
npu-smi info -m
for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
if fuser -v /dev/davinci6 /dev/davinci7;then exit 42;fi
nohup python3 -B watch.py </dev/null >watch.out 2>&1 &
echo $! >watch.pid
for k in b p;do
  date -Is
  bash guard_wait.sh "g$k" 2 "sc$k" audit >"g$k.wait" 2>&1
  for r in 0 1;do grep "PRIVATE_GUARD_OK rank=$r arm=$k" "g$k.log";done
  python3 -B - "g$k.devices" <<'PY'
import re,sys
from pathlib import Path
log=Path(sys.argv[1]).read_text()
seen=set(re.findall(r"Process id:\s*(\d+)",log))
procs=re.findall(r"^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\S+)",log,re.M)
parents={pid for pid,_,cmd in procs if cmd in ("pt_elastic","torchrun")}
workers={pid for pid,ppid,cmd in procs if ppid in parents and cmd.startswith("python")}
assert seen==workers and len(workers)==2 and "sampling failed" not in log,(seen,workers)
PY
done
date -Is
