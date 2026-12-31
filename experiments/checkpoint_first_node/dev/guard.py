"""Executed by the existing two-card guard launcher."""
import hashlib
import os
from pathlib import Path
import time
import torch
import torch_npu
import torch.utils.checkpoint as c
from cases import exercise

rank=int(os.environ["LOCAL_RANK"])
assert os.environ["WORLD_SIZE"]=="2" and rank in (0,1) and os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="6,7"
src=Path("overlay/checkpoint_scratch.py").resolve()
assert src==Path(c.__file__).resolve()
assert hashlib.sha256(src.read_bytes()).hexdigest()=="31e319982f9bdb8cda6184281f4e263261ec388335cdb97dbb43e1c24cc93884"
assert c._npu_ckpt_enable and c._npu_ckpt_bound and c._npu_ckpt_audit and c._npu_ckpt_progress is None
arm={"1":"n","0":"b"}[os.environ["TORCH_NPU_CKPT_FIRST_NODE"]]
assert c._npu_ckpt_first_node==(arm=="n")
dev=torch.device('npu',rank)
torch.npu.set_device(dev)
torch.manual_seed(1234)
exercise(c,dev,arm,torch.npu)
torch.npu.synchronize()
print(f"NODE_GUARD_OK rank={rank} arm={arm}",flush=True)
time.sleep(5)
