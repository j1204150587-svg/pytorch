#!/bin/bash
# Invoke explicitly from the new experiment root. No scheduler or cleanup runs on import.
set -euo pipefail
case "$1" in
  ab) legs=(ml1a ml1b ml2b ml2a) ;;
  bp) legs=(mp1b mp1p mp2p mp2b) ;;
  *) exit 31 ;;
esac
test ! -e STOP
test ! -e watch.done
test ! -e "memlink/$1"
kill -0 "$(cat watch.pid)"
test -s memlink/source.sha256
sha256sum --quiet -c memlink/source.sha256 scratch.sha256 frozen.sha256
python3 -B memlink/verify_mem.py "$1" --preflight
for leg in "${legs[@]}"; do
    test ! -e STOP
    test ! -e watch.done
    kill -0 "$(cat watch.pid)"
    sha256sum --quiet -c memlink/source.sha256 scratch.sha256
    bash batch_addr.sh "$leg:ml${leg: -1}:probe"
    python3 -B store_profiles_addr.py "$leg"
    python3 -B memlink/verify_mem.py "$1" --leg "$leg"
done
sha256sum --quiet -c memlink/source.sha256 scratch.sha256 frozen.sha256
python3 -B memlink/verify_mem.py "$1"
date -Is
