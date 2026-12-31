#!/bin/bash
set -euo pipefail
group=${1:-direct}
test ! -e STOP
case "$group" in
  direct) arm=a ;;
  solo) arm=o ;;
  dp) arm=d ;;
  *) exit 2 ;;
esac
test ! -e "audit_$group.json"
exec 7<batch_addr.sh
flock -n 7
kill -0 "$(cat watch.pid)"
sha256sum --quiet -c scratch.sha256 protocol.sha256 frozen.sha256 confirm/input.sha256
if [[ "$group" != direct ]]; then sha256sum --quiet -c confirm/supplement.sha256; fi
python3 -B - "$group" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,"confirm")
from paired_summary_sc import require_prior, verify_live, check_trigger
root,group = Path("."),sys.argv[1]
require_prior(root,group)
if group!="direct":
    check_trigger(root,group)
verify_live(root)
PY
bash batch_addr.sh "v${arm}1:sc${arm}:audit" "v${arm}2:sc${arm}:audit"
if [[ "$group" = direct ]]; then bash batch_addr.sh "vp2:scp:audit"; fi
docker exec -w "/job/$(basename "$PWD")" jd-hstu-infra-card89-20261211 python3 -B confirm/audit_direct.py "$group"
sha256sum --quiet -c scratch.sha256 protocol.sha256 frozen.sha256 confirm/input.sha256
