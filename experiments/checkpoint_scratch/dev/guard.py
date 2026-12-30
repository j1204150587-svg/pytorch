"""Standalone scratch scheduling guard tests. No training imports."""
from pathlib import Path
import os, time
from hashlib import sha256
from cases import require,exercise
import torch
import torch_npu
import torch.utils.checkpoint as c
r=int(os.environ["LOCAL_RANK"])
require(os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="6,7" and os.environ["WORLD_SIZE"]=="2" and r in (0,1),r)
dev=torch.device("npu",r)
torch.npu.set_device(dev)
torch.manual_seed(1234)
src=Path("overlay/checkpoint_scratch.py").resolve()
require(Path(c.__file__).resolve()==src and c._npu_ckpt_audit and c._npu_ckpt_enable, c.__file__)
on=bool(int(os.environ["TORCH_NPU_CKPT_SCRATCH"]))
require(on==c._scratch==c._int_enabled==c._int_demand and not c._reuse_ready,on)
print("SCRATCH_SOURCE",r,sha256(src.read_bytes()).hexdigest(),flush=True)
x=torch.arange(256,0,-1,dtype=torch.float32).to(dev).requires_grad_(True)
exercise(c,x,on)
torch.npu.synchronize()
before=dict(c._npu_ckpt_counts)
with torch.npu.stream(torch.npu.Stream(device=dev)):
    val=c.checkpoint(lambda t:t.sort().values,x,use_reentrant=False)
torch.npu.synchronize()
torch.testing.assert_close(val,x.sort().values,rtol=0,atol=0)
for k in ('integer_frames','integer_scratch_write','integer_demand_activated'):
    require(c._npu_ckpt_counts.get(k,0)==before.get(k,0),k)
if on:
    k='integer_demand_fallback'
    require(c._npu_ckpt_counts.get(k,0)==before.get(k,0)+1,k)
print(f"SCRATCH_GUARD_OK rank={r} enabled={int(on)}",flush=True)
time.sleep(5)
