"""Real CPU autograd, checkpoint and dispatch. Stream calls are recorded stubs."""
import contextlib
import json
import platform
import sys
import types
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode as current

from cases import exercise, require

class Mark:
    def __init__(self, stream):
        self.stream = stream

    def query(self):
        return True


class Stream:
    device = torch.device("cpu")

    def __init__(self, module, name):
        self.module = module
        self.name = name

    def record_event(self):
        self.module.trace.append(("record", self.name))
        return Mark(self.name)

    def wait_event(self, event):
        self.module.trace.append(("wait", self.name, event.stream))

    def synchronize(self):
        self.module.trace.append(("sync", self.name))


class Device:
    def __init__(self):
        self.trace = []
        self.default = self.active = Stream(self, "origin")
        self.created = 0
        self.capture = False

    def Stream(self, device):
        self.created += 1
        return Stream(self, f"side_{self.created}")

    def default_stream(self):
        return self.default

    def current_stream(self, device=None):
        return self.active

    def is_initialized(self):
        return True

    def is_current_stream_capturing(self):
        return self.capture

    @contextlib.contextmanager
    def stream(self, side):
        previous, self.active = self.active, side
        try:
            yield
        finally:
            self.active = previous


@contextlib.contextmanager
def load(source, demand, reuse=True):
    c = types.ModuleType("checkpoint_cpu")
    c.__file__ = "in_memory_checkpoint.py"
    device = Device()
    key = 'and device_type == "npu":'
    require(source.count(key) == 1, key)
    source = source.replace(key, 'and device_type == "cpu":')
    with patch.dict("os.environ", TORCH_NPU_CKPT_SIDE_AUDIT="0", TORCH_NPU_CKPT_SIDE_BOUND="2",
                    TORCH_NPU_CKPT_SIDE_STREAM="1", TORCH_NPU_CKPT_PROGRESS="0",
                    TORCH_NPU_CKPT_INTEGRAL="0", TORCH_NPU_CKPT_REUSE_READY="0",
                    TORCH_NPU_CKPT_DEMAND="0",TORCH_NPU_CKPT_SCRATCH=str(int(demand))):
        exec(compile(source, c.__file__, "exec"), c.__dict__)
    c._infer_device_type = lambda *args: "cpu"
    c._get_device_module = lambda kind: device
    c._npu_ckpt_audit = True

    def protect(x, stream):
        device.trace.append(("protect", stream.name))

    with patch.object(torch.Tensor, "record_stream", protect):
        yield c, device
    clean(c)


def clean(c):
    require(current() is None and getattr(c._npu_ckpt_tls, "parent", None) is None, "stale frame")
    require(not torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.Python),
            "stale Python dispatch key")


def emit(**values):
    print(json.dumps(values, sort_keys=True), flush=True)



from pathlib import Path
for enabled in (False,True):
    with load(Path('overlay/checkpoint_scratch.py').read_text(encoding='utf8'),enabled) as (c, d):
        x=torch.arange(256,0,-1,dtype=torch.float32,requires_grad=True)
        exercise(c,x,enabled)
        clean(c)
        print('cpu_trace',len(d.trace))
print('CPU_SCRATCH_OK')
