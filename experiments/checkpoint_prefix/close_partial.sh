#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67prefix-naclyq
test -s STOP
test "$(cat formal_bf.status)" = 1
test "$(tail -1 formal_bf.out)" = 'ValueError: STOP'
test ! -f nf_bf_1_2_a.exit
test ! -e finish.status
test ! -e watch.done
test "$(grep -c '^test ! -e STOP$' finish.sh)" = 1
python3 -B - <<'PY'
import json,pathlib
p=pathlib.Path
m=json.loads(p('paired_bf.json').read_bytes())
assert list(m['blocks']) == ['steady_aa','steady_bb']
assert m['attempts'][-1]['reason']=='STOP' and len(m['attempts'])==3
assert m['attempts'][-1]['block']=='phase_aa'
assert len(list(p('.').glob('*.exit')))==18
p('refs/stopped.log').write_text('User requested close. No formal contrasts. STOP '+p('STOP').read_text())
PY
sed 's/^test ! -e STOP$/test -s STOP/' finish.sh | bash
