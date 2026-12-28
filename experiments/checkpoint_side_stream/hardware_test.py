"""NPU dependency checks separate from all model comparisons."""
import contextlib
import json
import os
import torch
import torch_npu
import torch.utils.checkpoint as c

rank=int(os.environ["LOCAL_RANK"])
device=torch.device("npu",rank)
torch.npu.set_device(device)
torch.manual_seed(1234)
torch.npu.manual_seed(1234)
source=(torch.arange(2400,dtype=torch.float32).reshape(12,200)/1200-1).to(device)
counts=c._npu_ckpt_counts
def body(t):
    v=t.sin()
    return (v*v+t*0.5)*0.75
def under_checkpoint(t,**kwargs):
    return c.checkpoint(body,t,use_reentrant=False,**kwargs)
def evaluate(x,mode):
    u=x.clone().requires_grad_()
    z=u
    for _ in range(5):
        if mode=="plain":
            z=body(z)
        elif mode=="context":
            z=under_checkpoint(z,context_fn=lambda:(contextlib.nullcontext(),contextlib.nullcontext()))
        else:
            z=under_checkpoint(z)
    z.sum().backward()
    return [a.detach().float().cpu() for a in (z,u.grad)]
def close(ref,out):
    for x,y in zip(ref,out):torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-6)
ref=evaluate(source,"plain")
start=counts['replay']
for _ in range(4):
    close(ref,evaluate(source,"eligible"))
enabled=c._npu_ckpt_enable
assert counts["replay"]-start==(20 if enabled else 0),counts
before=counts["replay"]
close(ref,evaluate(source,"context"))
alt=torch.npu.Stream(device=device)
torch.npu.synchronize()
with torch.npu.stream(alt):
    close(ref,evaluate(source,"other_stream"))
torch.npu.synchronize()
assert counts["replay"]==before
# Force a second graph id. It must use the original recomputation path.
x=source.detach().clone().requires_grad_()
y=under_checkpoint(x).sum()
y.backward(retain_graph=True)
grad=x.grad.detach().clone()
x.grad=None
n=counts["replay"]
y.backward()
torch.testing.assert_close(x.grad,grad,atol=2e-6,rtol=2e-6)
assert counts["replay"]==n
# An error during recomputation must rejoin and surface exactly once.
calls=[]
def fail(t):
    calls.append(1)
    a=t.sin()
    if len(calls)>1:
        raise RuntimeError("test failure in replay")
    return a*a
try:
    c.checkpoint(fail,x,use_reentrant=False).sum().backward()
except RuntimeError as e:
    assert "test failure in replay" in str(e),str(e)
else:
    raise RuntimeError("failure suppressed")
assert len(calls)==2
torch.npu.synchronize()
assert counts["joined"]==counts["replay"]
print("HARDWARE_TEST_OK",rank,enabled,json.dumps(dict(counts),sort_keys=True),flush=True)
