"""Independent semantic and activation gate. The training program is separate."""
import ctypes
import json
import os
from pathlib import Path
import sys

dest, value = Path(sys.argv[1]), sys.argv[2]
os.environ.update(NPU_HSTU_SCALAR_STACK_CAT=value, NPU_HSTU_STACK_COUNT="1",
                  TORCH_NPU_QUEUE_NOTIFY_FULL_ONLY="0")
import torch
import torch_npu
from torch_npu import npu
npu.set_device(0)
lib_path = Path(torch_npu.__file__).parent / "lib/libtorch_npu.so"
native = ctypes.CDLL(str(lib_path))
native.hstu_stack_counter.restype = ctypes.c_uint64
native.hstu_stack_counter.argtypes = [ctypes.c_uint]
def counts():
    return [native.hstu_stack_counter(i) for i in (0, 1)]
checks = []
def compare(tag, seq, dim, expect_active):
    begin = counts()
    result = torch.stack(seq, dim)
    after = counts()
    ref = torch.stack([x.cpu() for x in seq], dim)
    torch.testing.assert_close(result.cpu(), ref, rtol=0, atol=0, equal_nan=True)
    assert result.untyped_storage().data_ptr() != seq[0].untyped_storage().data_ptr()
    assert after[0] - begin[0] == int(bool(int(value)) and expect_active), (tag, begin, after)
    checks.append([tag, begin, after])
for n in (512, 1051, 1052, 1053):
    base = torch.arange(n + 5, dtype=torch.float32).npu()
    seq = list(base[3:3+n].unbind())
    compare(f"offset-{n}", seq, 0, n == 1052)
base = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 2.0]).npu()
seq = [base[i % 5] for i in range(1052)]
compare("alias-nonfinite-negative-dim", seq, -1, True)
bf16 = [torch.ones((), device="npu", dtype=torch.bfloat16)] * 1052
compare("dtype-fallback", bf16, 0, False)
compare("nonscalar-fallback", [x.reshape(1) for x in seq], 0, False)
stream = npu.Stream()
with npu.stream(stream):
    bases = torch.arange(1052, dtype=torch.float32, device="npu", requires_grad=True)
    result = torch.stack(bases.unbind())
    result.sum().backward()
    torch.testing.assert_close(bases.grad.cpu(), torch.ones(1052), rtol=0, atol=0)
stream.synchronize()
try:
    torch.stack(seq, 1)
except (IndexError, RuntimeError):
    pass
else:
    raise ValueError("bad scalar stack dimension accepted")
dest.write_text(json.dumps({"switch": value, "library": str(lib_path), "checks": checks,
                           "counts": counts(), "gradient": "ok", "second_stream": "ok"})+"\n")
