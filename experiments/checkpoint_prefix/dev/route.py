"""CPU checkpoint and stream stubs. Reproduce activation with and without first-step route checks."""
from pathlib import Path
import torch, sys
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/"dev"))
from cpu import load
path=base/"overlay/checkpoint_scratch.py"
def route(x, mode):
    w,ids=torch.topk(torch.softmax(x.float(), -1), k=5, dim=-1)
    w /= w.sum(dim=-1,keepdim=True)
    w = w.to(torch.bfloat16)
    if mode == "opaque":
        _ = torch.nonzero(ids)
    elif mode == 'cpuaudit':
        with torch.no_grad():
            mask = torch.ones(x.shape[0],dtype=torch.bool)
            a = ids.cpu()[mask]
            y = w.float().cpu()[mask]
            counts = torch.bincount(a.flatten(),minlength=x.size(-1))
            err = (y.sum(1)-1.).abs().max().item()
            if not torch.isfinite(y).all() or (y<0).any():raise ValueError
            if (a.sort(1).values.diff(dim=1)==0).any():raise ValueError
    flat = ids.flatten().long()
    order = flat.float().argsort()
    freq = w.new_zeros(x.size(-1),dtype=torch.float32)
    freq.scatter_add_(0,flat,torch.ones_like(flat,dtype=torch.float32))
    grouped = x.index_select(0,order // 5)
    ends=freq.cumsum(0).long()
    idx = torch.empty_like(order)
    idx.scatter_(0,order,torch.arange(order.numel(),device=order.device))
    gathered=grouped.index_select(0,idx)
    return (gathered.view(x.size(0),5,-1).float()*w.float().unsqueeze(-1)).sum(1) + ends.float()

torch.manual_seed(1234)
for arm in ("f","j"):
    for case in ("baseline","opaque","cpuaudit"):
        with load(path,arm) as (c,d):
            x=torch.rand(32,32,requires_grad=True,dtype=torch.bfloat16)
            ref=x.detach().clone().requires_grad_(True)
            out=c.checkpoint(lambda t:route(t,case),x,use_reentrant=False)
            out.sum().backward()
            expected=route(ref,case)
            expected.sum().backward()
            torch.testing.assert_close(expected,out,rtol=0,atol=0)
            torch.testing.assert_close(ref.grad,x.grad,rtol=0,atol=0)
            row={k.removeprefix("integer_prefix_"):v for k,v in c._npu_ckpt_counts.items() if k.startswith("integer_prefix_")}
            assert row["mark"]==row["armed"]==row["join"]==row["wait"]==1
            assert row["factory"]==row["input"]==1+(case=="baseline")
            assert row["op_aten.ones_like.default"]==1
            assert row.get("op_aten.new_zeros.default",0)==row.get("write",0)==row.get("op_aten.scatter_add_.default",0)==int(case=="baseline")
            print(arm,case,row)
