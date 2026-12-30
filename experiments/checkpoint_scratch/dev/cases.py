import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode as current

def require(ok, thing):
    if not ok:
        raise AssertionError(thing)

def exercise(c, sample, enabled):
    def op(x, kind):
        warm = x.sort().values
        order = x.argsort()
        out = warm.new_zeros(x.numel(),dtype=torch.float32)
        ones = torch.ones_like(order,dtype=torch.float32)
        if kind == 'view':
            out = out.view(-1)
        if kind == 'observed':
            out.add_(2.)
        if kind == 'grad':
            ones = x
        out.scatter_add_(0,order,ones)
        if kind == 'abort':
            raise ZeroDivisionError
        if kind == 'conflict':
            ones.zero_()
        v = warm.index_select(0,order // 2)
        z = out.cumsum(0)
        inv = torch.empty_like(order)
        inv.scatter_(0,order,torch.arange(order.numel(),device=order.device))
        return v + x.index_select(0,inv) + z + ones
    def clean():
        require(current() is None and getattr(c._npu_ckpt_tls,'parent',None) is None,'frame leak')
    def changed(base):
        return {k:n-base.get(k,0) for k,n in c._npu_ckpt_counts.items() if n!=base.get(k,0)}
    for case in ['regular','view','observed','grad','conflict','abort','regular']:
        clean()
        expected=enabled and case in ('regular','conflict','abort')
        x=sample.detach().clone().requires_grad_(True)
        before=dict(c._npu_ckpt_counts)
        try:
            val = c.checkpoint(lambda t:op(t,case), x, use_reentrant=False)
        except ZeroDivisionError:
            require(case=='abort',case)
        else:
            require(case!='abort',case)
            val.sum().backward()
            ref=sample.detach().clone().requires_grad_(True)
            result=op(ref,case)
            result.sum().backward()
            torch.testing.assert_close(val,result,rtol=0,atol=0)
            torch.testing.assert_close(x.grad,ref.grad,rtol=0,atol=0)
        clean()
        cnt=changed(before)
        print(case,enabled,cnt,flush=True)
        require(cnt.get('integer_scratch_write',0)==int(expected),cnt)
        require(cnt.get('integer_join',0)==int(expected)+int(enabled and case!='abort'),cnt)
        require(cnt.get('integer_calls',0)==int(expected)+(3 if expected else 1)*int(enabled and case!='abort'),cnt)
        require(not cnt.get('integer_unexpected'),cnt)
    print("SCRATCH_CASES_OK", enabled,flush=True)
