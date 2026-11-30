# Reproduce the Ascend 910 BF16 scalar-div experiment

Apply [side-div.patch](side-div.patch) at the root of op-plugin `eaf6b55812a1998a4a40e485e3b2861a40e9c2f6` with `git apply`. Rebuild DivKernelNpuOpApi.cpp and relink using the other TorchNPU objects from `e3cda6399cb194c813530222478ea018f5aca5c9`. The original TU SHA-256 is `c22502e60a9cbc1653e498d99ce0c1923584c0c8a18879cd1a6d40afdc6e0fb0`. The patched TU is `10877cbbdbd3537821d010c98b5f58edc73ef4ed89439d4bfb291cde3cbca061` and the measured ELF is `393c809738515b3bf0fc62de198e9c0c38d45b3ebb25e9801bc33f82c58fafe9`.

Both arms use Task Queue Mode 1, the default ACLNN cache and the existing forward and backward embedding optimizations. Start separate processes with `NPU_HSTU_SIDE_DIV=off` and `NPU_HSTU_SIDE_DIV=compact_mul`. Set `NPU_HSTU_SIDE_DIV_AUDIT=1` for native activation and fallback counts during the correctness checks. Leave this variable unset for timed runs.

The selected path applies to a BF16 input divided by the scalar 4, with shape [B,L,4,64], B in 1–4 and L in 12–32, and a zero stride along its four-lane dimension. It takes a compact [B,L,1,64] view at the input's existing offset and multiplies by a stream-local [1,1,4,1] tensor of 0.25 into the original, independently allocated contiguous output.

On the original 910 package, run `python div_probe.py SCHEDULE OUTPUT`, then `python measure_probe.py TRACE_VIEW_JSON OUTPUT/physical.json` and `python select_div.py OUTPUT`. The [selection result](decision.json) records bit-pattern and device-launch checks for all three implementations. On the patched package, run `python native_gate.py SCHEDULE RESULT_JSON decision.json ARM` separately with ARM set to A and B to exercise the native entry point. Use the training workspace's original dynamic schedule.
