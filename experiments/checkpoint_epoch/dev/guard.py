"""Run with the original two-rank audit launcher and its checkpoint overlay."""
from hashlib import sha256
import os
from pathlib import Path
import time

import torch
import torch_npu
import torch.utils.checkpoint as c

from cases import exercise, require


r = int(os.environ["LOCAL_RANK"])
require(os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "6,7" and
        os.environ["WORLD_SIZE"] == "2" and r in (0, 1), r)
dev = torch.device("npu", r)
torch.npu.set_device(dev)
torch.manual_seed(1234)
src = Path("overlay/checkpoint_scratch.py").resolve()
require(Path(c.__file__).resolve() == src, c.__file__)
require(os.environ["TORCH_NPU_HCCL_STAGE_INPUT"] == "1" and
        os.environ["TORCH_NPU_CKPT_PROGRESS"] == "0", "D+R required")
switches = (os.environ["TORCH_NPU_CKPT_SCRATCH"], os.environ["TORCH_NPU_CKPT_EPOCH"])
arm = {("0", "0"): "b", ("1", "0"): "s", ("1", "1"): "t"}[switches]
print("EPOCH_SOURCE", r, arm, sha256(src.read_bytes()).hexdigest(), flush=True)
x = torch.arange(256, 0, -1, dtype=torch.float32).to(dev).requires_grad_(True)
exercise(c, x, arm, torch.npu)
torch.npu.synchronize()
print(f"EPOCH_GUARD_OK rank={r} arm={arm}", flush=True)
time.sleep(5)
