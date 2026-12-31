#!/bin/bash
set -euo pipefail
test "$(basename "$PWD")" = q67asym-eispXl
test ! -e STOP
test ! -e launch.sh
sha256sum --quiet -c local.sha256
r=../q67residue-w1dzlm
test "$(cat "$r/finish.status")" = 0
(
 cd "$r"
 echo '75e9e00b8269c9b64b91c05e41c6da2a1966a510d29a14ebe4a42f06a4969756  micro_wait.sh
75402cc2587789cc8dba850d501e234ed94d09bf536ba45fba17bc290382a7c0  micro_launch.sh
ccb0ac3ff7b30a3ee52d33b9ced1c423aef3094d1a33869ba6d977f7f2c63765  micro_run.sh
9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420  frozen.sha256' | sha256sum -c -
)
cp -a "$r"/{launch.sh,run.sh,affinity.sh,workload,frozen.sha256} .
for d in five deps weights;do ln -s ../qmoe67-next-WHmUvS/"$d" .;done
sha256sum --quiet -c frozen.sha256
sed 's/micro_launch/slot_launch/g' "$r"/micro_wait.sh >slot_wait.sh
sed 's/micro_run/slot_run/g' "$r"/micro_launch.sh >slot_launch.sh
sed -e 's/micro_launch/slot_launch/g;s/micro_run/slot_run/g;s|alignment.py|probe/slot.py|g' -e '/^set -x/i sha256sum --quiet -c pinned.sha256' "$r"/micro_run.sh >slot_run.sh
sha256sum *.sh probe/*.py probe/*.md local.sha256 frozen.sha256 >pinned.sha256
sha256sum --quiet -c pinned.sha256
sha256sum pinned.sha256
date -Is
