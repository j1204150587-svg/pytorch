# Only the original runner's probe mode forwards this hook as the first sitecustomize.
[[ "$mode" = probe && "$variant" = mlp ]] || return 45
source variant-scp.sh || return 46
export Q67_MEMORY_ARM=p
export PYTHONPATH="$PWD/memlink:$PYTHONPATH"
sha256sum memlink/sitecustomize.py memlink/ml_front.py variant-scp.sh || return 47
