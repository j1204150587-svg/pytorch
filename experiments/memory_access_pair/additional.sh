#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67memlink-h6OgZd
test "$(cat measure.status)" = 0
test ! -e STOP
test ! -e watch.done
kill -0 "$(cat watch.pid)"
grep -q screen_passed_review_correctness_and_traces ../q67private-zbLPLg/paired_bp_summary.csv
sha256sum --quiet -c local.sha256 scratch.sha256 memlink/source.sha256 frozen.sha256
bash memlink/sample.sh bp
python3 -B memlink/verify_mem.py bp --check
date -Is
