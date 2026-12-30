#!/bin/bash
set -euo pipefail
test ! -e STOP
while ! test -e after_pmu.status;do test ! -e STOP;sleep 4;done
test "$(cat short.status)" = 0
test "$(cat pmu.status)" = 0
test "$(cat after_pmu.status)" != 0
test ! -e formal.out
test ! -e paired_bs.json
kill -0 "$(cat watch.pid)"
test ! -e STOP
sha256sum --quiet -c scratch.sha256 protocol.sha256 rescreen/input.sha256 formal/formal.sha256
date -Is
python3 -B rescreen/clean.py --run
python3 -B rescreen/clean.py --check
test ! -e STOP
python3 -B rescreen/paired_sc.py bs --stage all --preflight
date -Is
rc=0
python3 -B rescreen/paired_sc.py bs --stage all >formal.out 2>&1 || rc=$?
echo "$rc" >formal.status
date -Is
exit "$rc"
