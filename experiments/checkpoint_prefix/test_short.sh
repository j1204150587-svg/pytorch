#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67prefix-naclyq
test ! -e STOP
test "$(cat series.status)" = 0
test ! -e short.out
sha256sum --quiet -c local.sha256 scratch.sha256 protocol.sha256 rescreen/input.sha256
python3 -B - <<'PY'
from pathlib import Path
import json
s=json.loads(Path("refs/prefix_check.json").read_bytes())
assert s['structural_pass'] and not s['issue_count'] and not s['self_test']
assert s['frames']==672 and s['runs']==['db','df','d2f','d2b']
assert s['pair']=='bf' and s['device_gate_pass'] and s['both_orders_early_shorter'] and s['both_orders_union_saved_gt_7_6ms'] and s['inputs']==24
assert s["sources"][0]["manifest_sha256"]==__import__("hashlib").sha256(Path("refs/traces.sha256").read_bytes()).hexdigest()
assert s["sources"][0]["archive_sha256"]==__import__("hashlib").sha256(Path("preview.tgz").read_bytes()).hexdigest()
PY
date -Is
rc=0
bash short.sh >short.out 2>&1 || rc=$?
echo "$rc" >short.status
test "$rc" = 0 || exit "$rc"
python3 -B rescreen/clean.py --run
python3 -B rescreen/clean.py --check
date -Is
