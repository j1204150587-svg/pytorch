# Reproduce the FP32 scalar Stack experiment

The opt-in op-plugin experiment starts from TorchNPU `e3cda6399cb194c813530222478ea018f5aca5c9`. Run the branch's existing CMake/code generation first. The input is the generated `build/embedding/StructKernelNpuOpApi.cpp`, including both existing embedding descriptor patches.

In a private copy of the generated source directory, apply [candidate.patch](candidate.patch) with `git apply --no-index`, then rebuild that translation unit and relink using the same build's remaining objects. Both performance arms load this library. Set `NPU_HSTU_SCALAR_STACK_CAT=0` for the baseline and `1` for the candidate. Use Task Queue Mode 1, enable both embedding descriptor patches, and use the default ACLNN cache. Disable `NPU_HSTU_STACK_COUNT` for performance and enable it in the semantic audit.

The branch selects exactly 1,052 ordinary FP32 NPU scalars in ND format, dim 0 or −1, outside graph capture. It builds length-one views and sends them to `aclnnCat` with a fresh output. The [operator gate](gate.py) covers offsets, repeated inputs, a second stream, gradients and fallback sizes. The [ZeRO-2 gate](overflow_gate.py) checks finite updates and forced nonfinite skips.

The generated input SHA-256 was `c4cb766b27e8073090e5339be5e01e8b59436c53b2c7f8d3d7fd1567095f52e5`. Applying this patch reproduces the measured generated source `2944d540ab8b7cedd280d6e2a9dc59984ac132deff15fbaf14a3cf312fd37bc1` and header `5b003748f38bcb082bfbb9c980a6a810f85e9822a069a5d4bbe280d54e74f1f8`. The Ascend 910 arm loaded `libtorch_npu.so` with SHA-256 `44ac9117d9ffc452a7ce9fb094f3369962f88bc0574ae13033672a175f4f2330`.
