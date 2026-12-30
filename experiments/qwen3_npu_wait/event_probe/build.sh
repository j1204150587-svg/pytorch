#!/bin/bash
# Run in the experiment root inside the original container.
set -euo pipefail
lib=five/torch_npu/lib/libtorch_npu.so
echo "cc3bf1add132ec7a8fdf8a8950ebed29820d29e04abcad2621ee1b6c97f1fe64  $lib" | sha256sum -c -
readelf -dW "$lib" | grep 'NEEDED.*libascendcl.so'
readelf -rW "$lib" | grep 'JUMP_SLOT.*aclrtSynchronizeEvent'
readelf --dyn-syms -W "$lib" | grep -E 'NPUEvent11synchronize|aclrtSynchronizeEvent'
cc -O2 -std=c11 -fPIC -shared -Wall -Wextra -Werror -Wl,-z,defs -Wl,-z,now \
    -o event_probe/libq67_probe.so event_probe/event_probe.c -ldl
sha256sum event_probe/libq67_probe.so overlay/checkpoint_progress.py
test ! -e variant-eventprobe.sh || cmp variant-eventprobe.sh event_probe/variant-eventprobe.sh
cp event_probe/variant-eventprobe.sh variant-eventprobe.sh
