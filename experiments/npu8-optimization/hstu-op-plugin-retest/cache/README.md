# Reproduce the long TensorList cache experiment on Ascend 910

Use TorchNPU `e3cda6399cb194c813530222478ea018f5aca5c9` and its op-plugin `eaf6b55812a1998a4a40e485e3b2861a40e9c2f6`. After the normal CMake generation, copy the build's `CatKernelNpuOpApi.cpp` (input SHA-256 `d91a29e7aa581092a9b838760e83af36b8508043fd33f12546e53657fef53131`) into a private source directory. Apply [cat.patch](cat.patch) there with `git apply --no-index`. Use the original Cat compile command with that source and relink with the other objects from the same build. The patched Cat source SHA-256 is `f9b998ea706115c6cb38b72e829f924fba61acdea0e125ec63c16c7f466563ef`.

For the optional two-operator diagnosis, copy the branch's generated embedding/StructKernelNpuOpApi.cpp into the same directory as `StructKernelNpuOpApi.cpp` and apply [stack-diagnostic.patch](stack-diagnostic.patch) there. For Cat-only performance measurements use the branch's original Struct object.

Run each arm in a fresh process. Both arms load the same Cat-only library, use Task Queue Mode 1, both embedding descriptor optimizations, and the default CANN cache setting. With `NPU_OP_PLUGIN_LONG_KEY=off` the original lookup runs. With `wide` the functional Cat call can hash the full ordered metadata for exactly 1,052 inputs with a valid key of 8,193–65,536 bytes. The serializer registers the current tensor storage addresses. CANN performs the executor lookup and the original queue callback launches the result.

For a diagnostic run, set `NPU_OP_PLUGIN_LONG_KEY_LOG` to a fresh JSONL filename in a writable directory. Mode `audit` records the original lookup and exact metadata repeats. Mode `wide` records actual widened-key hits. Compare with [audit_summary.py](audit_summary.py). Leave the log variable unset for timed runs.

The [two-stream value probe](value_probe.py) covers offsets, live outputs and fallback sizes. With mode `wide` and a fresh log, run `python cat_hit_probe.py --device npu:0 --out hit-result.json` to exercise the [training input lengths](host88-cat-shapes.json), compare successive outputs bitwise, and count actual executor hits with at least 1,052 changed storage addresses.

The Cat-only measured ELF SHA-256 is `1bcd77cdb05a620c269f24bc98728d5e2c8a3dc47f622271bc5888a2623ab74d`. Its Cat object is `86e2f9dc921e2d61dac73ee1bbbc27ded50e9c9b902251ca31cdd169587c7885` and the original Struct object is `a6170eb74bc5215dcac03d39cdc7d4c031b163935ac0a81510b52ed17d729c74`.
