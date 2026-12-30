"""Real two-rank collective and independent storage test. No model or optimizer."""
import os
import json
from pathlib import Path
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='6,7'
rank=int(os.environ['LOCAL_RANK'])
assert rank in (0,1) and int(os.environ['WORLD_SIZE'])==2
import torch
import torch_npu
import torch.distributed as dist
import _npu_collective_window as w
from torch.utils._python_dispatch import _get_current_dispatch_mode
assert w.enabled and w.audit
assert 'deferral' in torch.autograd.profiler.__file__ and 'deferral' in dist.distributed_c10d.__file__
assert 'sequence_pkg' in torch_npu.__file__
dev=torch.device("npu",rank)
torch.npu.set_device(dev)
torch.manual_seed(1234)
dist.init_process_group("hccl")
n=1<<24
x=torch.ones(n,dtype=torch.float32,device=dev)
src=torch.full((n,),rank+1,dtype=torch.float32,device=dev)
out=torch.empty(n*2,dtype=torch.float32,device=dev)
s=torch.npu.default_stream(dev)
def gather():
    dist.all_gather_into_tensor(out,src)
def clean():
    assert _get_current_dispatch_mode() is None
    assert w.tls.scope is None and s==torch.npu.current_stream()
    torch.npu.synchronize()
    assert torch.equal(out[:n],torch.ones_like(src)) and torch.equal(out[n:],torch.full_like(src,2))
def total():
    return w.stats["moved"]

def run():
    with torch.profiler.record_function("cold"):
        gather()
        x.fill_(3)
    clean()
    assert w.stats["cold"]==1 and total()==0,w.stats
    assert torch.equal(x,torch.full_like(x,3))
    v=x._version
    with torch.profiler.record_function("steady"):
        gather()
        x.neg_()
        x.abs_()
    clean()
    assert x._version==v+2 and total()==2 and torch.equal(x,torch.full_like(x,3)),w.stats
    with torch.profiler.record_function("conflict"):
        gather()
        src.zero_()
    clean()
    assert total()==2 and w.stats["alias"]==1,w.stats
    assert torch.equal(src,torch.zeros_like(src))
    src.fill_(rank+1)
    with torch.profiler.record_function("intervening-operation"):
        gather()
        tmp=x+1
        x.zero_()
    clean()
    assert total()==2 and torch.equal(tmp,torch.full_like(x,4)),w.stats
    with torch.profiler.record_function("ordered"):
        gather()
        marker=s.record_event()
        x.fill_(4)
    clean()
    assert w.stats["order_guard"] and total()==2,w.stats
    with torch.profiler.record_function("async"):
        handle=dist.all_gather_into_tensor(out,src,async_op=True)
        handle.wait()
        x.fill_(5)
    clean()
    assert total()==2
    try:
        with torch.profiler.record_function("raised"):
            gather()
            x.zero_()
            raise LookupError("guard")
    except LookupError:
        pass
    clean()
    assert total()==3 and torch.equal(x,torch.zeros_like(x)),w.stats
    assert not w.stats["unexpected"] and w.stats["armed"]==w.stats["closed"],w.stats
    import time
    time.sleep(10)
    print(f"FENCE_GUARD_OK {rank} {json.dumps(dict(w.stats),sort_keys=True)}",flush=True)
try:
    run()
finally:
    dist.destroy_process_group()
