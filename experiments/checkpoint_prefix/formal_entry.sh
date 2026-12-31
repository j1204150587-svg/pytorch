#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67prefix-naclyq
test ! -e STOP
test "$(cat series.status)" = 0
test "$(cat test_short.status)" = 0
kill -0 "$(cat watch.pid)"
test ! -e watch.done
echo 'edcc531722a33424b2da377da21c201f003f59a953a07870dc2d92339ee6e013  confirm/input.sha256'|sha256sum -c -
sha256sum --quiet -c confirm/input.sha256 rescreen/input.sha256 local.sha256 scratch.sha256 protocol.sha256 frozen.sha256
test "$#" -eq 1
group=$1
case "$group" in
  bf) python3 -B rescreen/clean.py --check;;
  direct|solo|dp)
    if ! test -f "audit_$group.json";then
      bash confirm/audit_direct.sh "$group"
    fi
    docker exec -w "/job/$(basename "$PWD")" jd-hstu-infra-card89-20261211 python3 -B confirm/audit_direct.py "$group" --check
    ;;
  *) exit 20;;
esac
date -Is
python3 -B confirm/paired_sc.py "$group" --stage all --preflight
python3 -B confirm/paired_sc.py "$group" --stage all
date -Is
python3 -B confirm/paired_summary_sc.py "$group" --check-only
if grep -q input_confounded "paired_${group}_summary.csv";then
    date -Is
    python3 -B confirm/diag_level0_sc.py --group "$group" --preflight
    python3 -B confirm/diag_level0_sc.py --group "$group" --run
    python3 -B confirm/diag_level0_sc.py --group "$group" --check-only
fi
date -Is
