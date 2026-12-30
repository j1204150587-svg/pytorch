source variant-eventprobe.sh
export PYTHONPATH="$PWD/event_pkg:$PYTHONPATH"
echo "0f855767a6fd1a1826eb49ea4b6351a83b2af6615d99bd9bb74519f34cf16b7c  event_pkg/torch_npu/lib/libtorch_npu.so" | sha256sum -c -
sha256sum event_pkg/torch_npu/lib/libtorch_npu.so
export TORCH_NPU_RECORD_GATE=1 TORCH_NPU_RECORD_AUDIT=0
if [[ "$mode" = audit ]];then export TORCH_NPU_RECORD_AUDIT=1;fi
echo "RECORD_CONF $TORCH_NPU_RECORD_GATE AUDIT $TORCH_NPU_RECORD_AUDIT"
