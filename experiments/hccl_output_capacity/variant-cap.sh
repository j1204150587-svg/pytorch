source variant-scb.sh || return 25
[[ "$mode" = short ]] || return 26
export TORCH_NPU_HCCL_STAGE_AUDIT=1
export PYTHONPATH="$PWD/probe:$PYTHONPATH"
echo "CAPACITY_OBSERVER=1 INPUT=$TORCH_NPU_HCCL_STAGE_INPUT STAGE_AUDIT=$TORCH_NPU_HCCL_STAGE_AUDIT"
sha256sum --quiet -c experiment.sha256 || return 27
