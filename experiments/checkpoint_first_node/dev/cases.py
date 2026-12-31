"""First-consumer scheduling. No training code or inputs."""
import torch


def exercise(c,device,arm,module=None):
    def body(x):
        return x.sin().cos().sin()
    def one(x):
        return x.sin()
    def run(fn,frames,expected):
        x=torch.linspace(-1,1,128,device=device).requires_grad_()
        y=x.detach().clone().requires_grad_()
        a,b=x,y
        c._npu_ckpt_counts.clear()
        for _ in range(frames):
            a=c.checkpoint(fn,a,use_reentrant=False)
            b=fn(b)
        a.sum().backward()
        b.sum().backward()
        assert torch.equal(a,b) and torch.equal(x.grad,y.grad)
        k=dict(c._npu_ckpt_counts)
        print('GUARD',arm,fn.__name__,k,flush=True)
        assert k.get('replay',0)==k.get('joined',0)==k.get('bound_mark',0)==expected
        n=expected if arm=='n' and fn==body else 0
        assert k.get('node_record',0)==n and k.get('node_wait',0)==max(0,n-1)
    run(body,3,3)
    run(body,2,2)  # previous graph must never feed the first replay
    run(one,3,3)
    if module is not None:
        aux=module.Stream(device=device)
        with module.stream(aux):
            run(body,3,0)
        aux.synchronize()
    run(body,1,1)
    run(body,3,3)
