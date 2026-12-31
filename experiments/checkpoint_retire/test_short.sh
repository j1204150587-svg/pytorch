#!/bin/bash
set -euo pipefail
test ! -e STOP
test "$(cat series.status)" = 0
test "$(cat pmu.status)" = 0
test ! -e short.out
test -s refs/screen_retire.json
sha256sum --quiet -c local.sha256 scratch.sha256 protocol.sha256 probe/pmu.sha256
python3 -B - <<'PY'
from pathlib import Path
import json
s=json.loads(Path('refs/screen_retire.json').read_bytes())
assert s['structural_pass'] and not s['issue_count']
PY
date -Is
rc=0
bash short.sh >short.out 2>&1 || rc=$?
echo "$rc" >short.status
test "$rc" = 0 || exit "$rc"
python3 -B rescreen/clean.py --run
python3 -B rescreen/clean.py --check
date -Is
