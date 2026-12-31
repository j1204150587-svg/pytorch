"""Run through the original two-card guard launcher."""
from hashlib import sha256
import os
from pathlib import Path
import time

import torch
import torch_npu
import torch.utils.checkpoint as c

from cases import exercise, require


rank = int(os.environ["LOCAL_RANK"])
require(os.environ["WORLD_SIZE"] == "2" and rank in (0, 1)
        and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "6,7", rank)
arm = {"1": "p", "0": "b"}[os.environ["TORCH_NPU_CKPT_PRIVATE"]]
require(os.environ["TORCH_NPU_HCCL_STAGE_INPUT"] == "1", "input staging disabled")
for flag in ("SCRATCH", "RETIRE", "EPOCH", "INTEGRAL", "REUSE_READY", "FIRST_NODE", "DEMAND", "PROGRESS"):
    require(os.environ.get("TORCH_NPU_CKPT_" + flag, "0") == "0", flag)
src = Path("overlay/checkpoint_scratch.py")
require(Path(c.__file__).resolve() == src.resolve(), c.__file__)
digest = sha256(src.read_bytes()).hexdigest()
manifest = Path("scratch.sha256").read_text(encoding="utf8").splitlines()
require([line for line in manifest if line.endswith("  " + src.as_posix())] ==
        [digest + "  " + src.as_posix()], "overlay digest")
print("PRIVATE_SOURCE", rank, arm, digest, flush=True)
dev = torch.device("npu", rank)
torch.npu.set_device(dev)
torch.manual_seed(1234)
exercise(c, dev, arm, torch.npu)
torch.npu.synchronize()
print(f"PRIVATE_GUARD_OK rank={rank} arm={arm}", flush=True)
time.sleep(5)
