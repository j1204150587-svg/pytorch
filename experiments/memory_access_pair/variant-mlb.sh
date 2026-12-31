# Only the original runner's probe mode forwards this hook as the first sitecustomize.
[[ "$mode" = probe && "$variant" = mlb ]] || return 45
source variant-scb.sh || return 46
export Q67_MEMORY_ARM=b
export PYTHONPATH="$PWD/memlink:$PYTHONPATH"
sha256sum memlink/sitecustomize.py memlink/ml_front.py variant-scb.sh || return 47
