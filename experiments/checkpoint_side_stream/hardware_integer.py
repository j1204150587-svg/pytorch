import os, torch, torch_npu
import torch.utils.checkpoint as c
r=int(os.environ["LOCAL_RANK"])
dev=torch.device("npu",r)
torch.npu.set_device(dev)
torch.manual_seed(1234)
u=torch.arange(256,dtype=torch.float32,device=dev).div_(256)
def f(t):
    s=t.sin()
    a=s.argsort(descending=True)
    b=s*s
    buff=torch.empty_like(a)
    tmp=torch.arange(a.numel(),device=dev)
    buff.scatter_(0,a,tmp)
    idx=buff.view(-1)
    x=t.index_select(0,idx)
    return x+b
def go(used):
    t=u.clone().requires_grad_(True)
    out=c.checkpoint(f,t,use_reentrant=False) if used else f(t)
    out.square().sum().backward()
    return [z.detach().cpu() for z in [out,t.grad]]
def compare(ref,trial):
    for x,y in zip(ref,trial):
        torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-6)
ref=go(False)
counts=c._npu_ckpt_counts
for i in range(5):
    compare(ref,go(True))
enabled=c._int_enabled
assert counts['integer_frames']==5*int(enabled),counts
if enabled:
    assert counts['integer_calls'] and counts['integer_join'],counts
frames=counts['integer_frames']
torch.npu.synchronize()
with torch.npu.stream(torch.npu.Stream(device=dev)):
    compare(ref,go(True))
torch.npu.synchronize()
assert counts['integer_frames']==frames,counts
def external(y,external):
    k=y.argsort()
    v=torch.empty_like(k)
    v.copy_(k)
    external.copy_(v)
    return y.index_select(0,external)
idx=torch.empty(256,dtype=torch.int64,device=dev)
t=u.clone().requires_grad_()
ans=c.checkpoint(external,t,idx,use_reentrant=False)
torch.testing.assert_close(ans.cpu(),u.cpu())
def fail(x):
    k=x.argsort()
    z=torch.empty_like(k)
    z.copy_(k)
    raise ValueError("intentional")
try:c.checkpoint(fail,t,use_reentrant=False)
except ValueError as e:assert str(e)=="intentional"
else:raise AssertionError("exception not propagated")
torch.npu.synchronize()
print("PASS",r,enabled,dict(counts))
