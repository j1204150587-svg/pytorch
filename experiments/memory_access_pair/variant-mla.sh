# Only the original runner's probe mode forwards this hook as the first sitecustomize.
[[ "$mode" = probe && "$variant" = mla ]] || return 45
source variant-sca.sh || return 46
export Q67_MEMORY_ARM=a
export PYTHONPATH="$PWD/memlink:$PYTHONPATH"
sha256sum memlink/sitecustomize.py memlink/ml_front.py variant-sca.sh || return 47
