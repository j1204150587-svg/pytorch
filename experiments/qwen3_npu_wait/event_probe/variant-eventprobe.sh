# Sourced by run.sh with the same mode, hyperparameters and affinity as replay.
source variant-replay.sh
[[ "$mode" = short || "$mode" = audit ]]
[[ "$TORCH_NPU_CKPT_PROGRESS" = 0 && "$TORCH_NPU_CKPT_SIDE_BOUND" = 2 ]]
export Q67_PROBE_DIR="$PWD/event_probe"
export PYTHONPATH="$Q67_PROBE_DIR:$PYTHONPATH"
sha256sum event_probe/{sitecustomize.py,checkpoint_entry.py,event_probe.c,libq67_probe.so}
