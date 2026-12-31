#!/bin/bash
set -euo pipefail
test ! -e STOP
test "$(basename "$PWD")" = q67prefix-naclyq
test "$(cat ../q67private-zbLPLg/finish.status)" = 0
test -s ../q67private-zbLPLg/archives.sha256
test "$(cat ../q67epoch-sGaTc6/finish.status)" = 0
test "$(cat setup.status)" = 0
for unit in guard audit sample;do
    test ! -e STOP
    test ! -e "$unit.out"
    sha256sum --quiet -c scratch.sha256 protocol.sha256
    date -Is
    echo "$unit"
    rc=0
    bash "$unit.sh" >"$unit.out" 2>&1 || rc=$?
    echo "$rc" >"$unit.status"
    test "$rc" = 0 || exit "$rc"
done
date -Is
