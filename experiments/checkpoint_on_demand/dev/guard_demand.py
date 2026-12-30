"""Independent single-process checks on each of the two pinned NPU ranks."""
import hashlib
import os
from pathlib import Path
import time

if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "6,7" or os.environ.get("WORLD_SIZE") != "2":
    raise RuntimeError("Run with the two-rank 6/7 launcher")
rank = int(os.environ["RANK"])
if rank not in (0, 1) or rank != int(os.environ["LOCAL_RANK"]):
    raise RuntimeError("Expected local ranks 0 and 1")

import torch
import torch_npu
import torch.utils.checkpoint as c

from demand_cases import exercise, require

source = Path("overlay/checkpoint_demand.py").resolve()
require(Path(c.__file__).resolve() == source, c.__file__)
require(c._npu_ckpt_bound and c._npu_ckpt_audit and c._npu_ckpt_enable, "required side flags")
require(c._int_demand == bool(int(os.environ["TORCH_NPU_CKPT_DEMAND"])), "demand flag")
print("DEMAND_SOURCE", rank, hashlib.sha256(source.read_bytes()).hexdigest(), flush=True)
device = torch.device("npu", rank)
torch.npu.set_device(device)
torch.manual_seed(1234)
x = torch.arange(256, 0, -1, dtype=torch.float32).to(device).requires_grad_(True)
exercise(c, x, f"rank{rank}_demand{int(c._int_demand)}")
torch.npu.synchronize()
before = dict(c._npu_ckpt_counts)
with torch.npu.stream(torch.npu.Stream(device=device)):
    result = c.checkpoint(lambda t: t.sort().values, x, use_reentrant=False)
torch.npu.synchronize()
torch.testing.assert_close(result, x.sort().values, rtol=0, atol=0)
for key in ("integer_frames", "integer_visits", "integer_demand_activated"):
    require(c._npu_ckpt_counts.get(key, 0) == before.get(key, 0), key)
if c._int_demand:
    key = "integer_demand_fallback"
    require(c._npu_ckpt_counts.get(key, 0) == before.get(key, 0) + 1, key)
print(f"DEMAND_GUARD_OK rank={rank} demand={int(c._int_demand)}", flush=True)
time.sleep(4)
