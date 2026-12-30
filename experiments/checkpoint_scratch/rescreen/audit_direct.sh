#!/bin/bash
# All-off 2+3 audits only after the BS contrast has passed.
set -euo pipefail
test ! -e STOP
test ! -e audit_direct.json
exec 7<batch_addr.sh
flock -n 7
kill -0 "$(cat watch.pid)"
sha256sum -c scratch.sha256 protocol.sha256 frozen.sha256
python3 -B - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,"rescreen")
from paired_summary_sc import require_prior, verify_live
require_prior(Path("."))
verify_live(Path("."))
PY
bash batch_addr.sh va1:sca:audit va2:sca:audit
docker exec -w "/job/$(basename "$PWD")" jd-hstu-infra-card89-20261211 python3 -B rescreen/audit_direct.py
sha256sum -c scratch.sha256 protocol.sha256 frozen.sha256
