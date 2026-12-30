"""Test dispatch logic on real CPU tensors, with mock stream and queue APIs."""
import os
os.environ["TORCH_NPU_COLLECTIVE_WINDOW"]="1"
os.environ["TORCH_NPU_WINDOW_AUDIT"]="1"
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import contextmanager
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode
import _npu_collective_window as w


class Stream:
    def __init__(self, name):
        self.name = name
    def wait_event(self, event):
        log.append(self.name+"<-"+event)
    def record_event(self):
        return self.name
    def synchronize(self):
        log.append(self.name+" sync")


@contextmanager
def stream(side):
    prev=backend.active
    backend.active=side
    try:
        yield
    finally:
        backend.active=prev


def record(x,s):
    log.append("protect "+s.name)


@contextmanager
def frame(t):
    buf=(w.storage_info(t,device),)
    w.enter()
    try:
        pre=w.prepare(device,buf,backend,origin)
        mode=w.install_mode(device,buf,backend,origin,pre)
        mode.__enter__()
        w.tls.scope[1]=mode
        yield mode
    finally:
        w.leave(None,None,None)
        assert backend.active is origin and _get_current_dispatch_mode() is None and w.tls.scope is None


if __name__=="__main__":
    torch.set_num_threads(1)
    device=torch.device("cpu")
    log=[]
    origin=Stream("main")
    backend=SimpleNamespace(current_stream=lambda device:backend.active,active=origin,
                            Stream=lambda device:Stream("aux"),stream=stream,
                            is_current_stream_capturing=lambda:False)
    n=1<<24
    x=torch.ones(n)
    y=torch.ones(n)
    w._SEQ=lambda:0
    with patch.object(torch.Tensor,"record_stream",record):
        with frame(y):
            x.zero_()
        assert w.stats["cold"]==1 and not log
        v=x._version
        with frame(y):
            x.fill_(5)
            x.neg_()
        assert w.stats["moved"]==2 and x._version==v+2 and x[0].item()==-5.0
        assert log==["aux<-main","protect aux","main<-aux","protect aux","main<-aux"],log
        with frame(x):
            x.zero_()
        assert w.stats["alias"]==1
        with frame(y):
            w._SEQ=lambda:1
            x.fill_(3)
        assert w.stats["order_guard"]==1
        with frame(y):
            z=x+1
            x.zero_()
        assert z[0].item()==4 and w.stats["other"]==1
        with frame(y):
            x.data=y
            x.zero_()
        assert w.stats["alias"]==2
        x=torch.ones(n)
        with frame(y):
            x.zero_()
        try:
            with frame(y):
                x.fill_(2)
                raise RuntimeError("expected")
        except RuntimeError as e:
            assert str(e)=="expected"
        assert w.stats["moved"]==3 and w.stats["closed"]==7+1
        assert w.stats["unexpected"]==0 and x[0].item()==2
    print("PASS",torch.__version__,log,w.stats)
