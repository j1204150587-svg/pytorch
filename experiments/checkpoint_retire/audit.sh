#!/bin/bash
set -euo pipefail
test ! -e STOP
test "$(cat guard.status)" = 0
kill -0 "$(cat watch.pid)"
sha256sum -c scratch.sha256 frozen.sha256 protocol.sha256
date -Is
for leg in vb:scb:audit vs1:scs:audit vu:scu:audit vs2:scs:audit; do
    bash batch_addr.sh "$leg"
    python3 -B - "${leg%%:*}" <<'PY'
from validate import leg,hits
from sys import argv
n=argv[1]
list(hits(n,leg(n,"audit",{})[1]))
PY
done
docker exec -w "/job/$(basename "$PWD")" jd-hstu-infra-card89-20261211 python3 -B validate.py audit
sha256sum -c scratch.sha256 frozen.sha256 protocol.sha256
date -Is
