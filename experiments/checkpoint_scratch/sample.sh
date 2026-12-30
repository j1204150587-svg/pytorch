#!/bin/bash
set -euo pipefail
test ! -e STOP
test "$(cat audit.status)" = 0
test -s audit_scratch.json
kill -0 "$(cat watch.pid)"
sha256sum -c scratch.sha256 frozen.sha256 protocol.sha256
date -Is
for leg in db ds d2s d2b; do
    bash batch_addr.sh "$leg:sc${leg: -1}:level2"
    python3 -B store_profiles_addr.py "$leg"
done
python3 -B validate.py level2
find db ds d2b d2s -type f \( -name trace_view.json -o -name step_trace_time.csv -o -name kernel_details.csv \) | sort >refs/files.log
test "$(wc -l <refs/files.log)" = 24
xargs -d '\n' sha256sum <refs/files.log >refs/traces.sha256
tar -cf - -T refs/files.log |gzip -1 >preview.tgz
sha256sum refs/traces.sha256 preview.tgz
sha256sum -c scratch.sha256 frozen.sha256 protocol.sha256
date -Is
