#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67private-zbLPLg
exec 4<batch_addr.sh
flock -n 4
test ! -e STOP
test ! -e watch.done
test ! -e archives.sha256
for u in setup guard audit sample series;do test "$(cat "$u.status")" = 0;done
sha256sum --quiet -c local.sha256 scratch.sha256 protocol.sha256 frozen.sha256 refs/traces.sha256 rescreen/input.sha256
if test -e rescreen/selected.csv;then
    test "$(cat test_short.status)" = 0
    python3 -B rescreen/clean.py --check
fi
python3 -B - <<'PY'
import json
from pathlib import Path
m={p.as_posix():p.stat().st_mtime for p in sorted(Path('.').glob('*/rank00[01]/metrics.json'))}
Path('refs/metric_times.json').write_bytes((json.dumps(m,indent=2)+'\n').encode())
PY
test "$(cat formal_bp.status)" = 0
sha256sum --quiet -c confirm/input.sha256
python3 -B confirm/paired_summary_sc.py bp --check-only
python3 -B confirm/diag_level0_sc.py --group bp --check-only
python3 -B pack_recovery.py --dry-run
date -Is >watch.done
sleep 6
{
 date -Is
 npu-smi info -m
 for chip in 0 1;do npu-smi info -t proc-mem -i 3 -c "$chip";done
 if fuser -v /dev/davinci6 /dev/davinci7;then echo DEVICE_BUSY;fi
 docker top jd-hstu-infra-card89-20261211 -eo pid,ppid,comm
 sha256sum -c local.sha256 scratch.sha256 frozen.sha256 protocol.sha256 refs/traces.sha256 rescreen/input.sha256
 sha256sum overlay/checkpoint_scratch.py addr_pkg/torch_npu/lib/libtorch_npu.so
 date -Is
} >refs/final_check.log 2>&1
if grep -q DEVICE_BUSY refs/final_check.log;then exit 44;fi
test "$(grep -c 'No process in device' refs/final_check.log)" = 2
python3 -B pack_recovery.py >pack.out
sha256sum -c archives.sha256
sha256sum archives.sha256
cat pack.out
date -Is
