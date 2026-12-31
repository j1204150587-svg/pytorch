"""Use real PyTorch CPU checkpoint, dispatch and gradients with stream stubs."""
import contextlib
from hashlib import sha256
from pathlib import Path
import platform
import types
from unittest.mock import patch


import torch

from cases import exercise

def require(ok, why):
    if not ok: raise ValueError(why)


ROOT = Path(__file__).resolve().parents[1]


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
        return False

    def synchronize(self):
        self.trace.append(("sync", "device"))

    @contextlib.contextmanager
    def stream(self, side):
        previous, self.active = self.active, side
        try:
            yield
        finally:
            self.active = previous


@contextlib.contextmanager
def load(src, arm):
    c = types.ModuleType("checkpoint_cpu")
    c.__file__ = "in_memory_checkpoint.py"
    device = Device()
    source = src.read_text(encoding="utf8")
    key = 'and device_type == "npu":'
    require(source.count(key) == 1, key)
    source = source.replace(key, 'and device_type == "cpu":')
    key='if tensor.device.type == "cpu":'
    assert source.count(key)==1
    source=source.replace(key,'if False:')
    with patch.dict("os.environ", TORCH_NPU_CKPT_SIDE_AUDIT="0", TORCH_NPU_CKPT_SIDE_BOUND="2",
                    TORCH_NPU_CKPT_SIDE_STREAM="1", TORCH_NPU_CKPT_PROGRESS="0",
                    TORCH_NPU_CKPT_FIRST_NODE=str(int(arm=="n"))):
        exec(compile(source, c.__file__, "exec"), c.__dict__)
    c._infer_device_type = lambda *args: "cpu"
    c._get_device_module = lambda kind: device
    c._npu_ckpt_audit = True  # count in process, without registering an atexit handler

    def protect(x, stream):
        device.trace.append(("protect", stream.name, x.data_ptr()))

    with patch.object(torch.Tensor, "record_stream", protect):
        yield c, device

src=ROOT/'overlay/checkpoint_scratch.py'
print(platform.python_version(),torch.__version__,sha256(src.read_bytes()).hexdigest())
for arm in ('b','n'):
    with load(src,arm) as (c,device):
        exercise(c,torch.device("cpu"),arm,device)
        assert device.current_stream()==device.default_stream()
        # Non-matching worker state, stream or graph must not introduce a dependency.
        if arm=="n":
            origin=device.current_stream()
            side=device.Stream(origin.device)
            ticket=types.SimpleNamespace(module=device,gid=55,origin=origin)
            event=origin.record_event()
            for prev in (None,(54,origin,None,event),(55,side,None,event),(55,origin,None,None)):
                n=len(device.trace)
                state=c._NpuFirstNode(ticket,side,prev)
                assert len(device.trace)==n
            state=c._NpuFirstNode(ticket,side,(55,origin,None,event))
            assert device.trace[-1]==("wait",side.name,origin.name)
            state.consumed(ticket,origin)
            assert state.closed and c._npu_ckpt_tls.first_node[-1] is None
            with patch.object(torch._C,'_current_graph_task_id',return_value=55):
                for kind in ('missing','stream','capture','old'):
                    state=c._NpuFirstNode(ticket,side,None)
                    if kind=='old':
                        c._NpuFirstNode(ticket,side,None)
                    with patch.object(device,"is_current_stream_capturing",return_value=kind=='capture'):
                        state.consumed(ticket,side if kind=='stream' else origin)
                    assert state.closed and c._npu_ckpt_tls.first_node[-1] is None
print('CPU_OK')
