#!/bin/bash
set -euo pipefail
test ! -e STOP
test "$(cat sample.status)" = 0
kill -0 "$(cat watch.pid)"
sha256sum -c scratch.sha256 frozen.sha256 protocol.sha256
date -Is
bash batch_addr.sh s1b:scb:short s1n:scn:short s2n:scn:short s2b:scb:short
python3 -B validate.py short
python3 -B interval_health.py
sha256sum -c scratch.sha256 frozen.sha256 protocol.sha256
date -Is
