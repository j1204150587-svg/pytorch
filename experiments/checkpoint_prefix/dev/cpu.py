"""Use real PyTorch CPU checkpoint, dispatch and gradients with stream stubs."""
import contextlib
from hashlib import sha256
from pathlib import Path
import platform
import types
from unittest.mock import patch


import torch

from cases import ARMS, clean, delta, exercise, require


ROOT = Path(__file__).resolve().parents[1]


class Mark:
    def __init__(self, stream, n):
        self.sequence = n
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
        return Mark(self.name, len(self.module.trace))

    def wait_event(self, event):
        self.module.trace.append(("wait", self.name, event.stream, event.sequence))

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
def load(src, arm, conflict=None):
    c = types.ModuleType("checkpoint_cpu")
    c.__file__ = "in_memory_checkpoint.py"
    device = Device()
    source = src.read_text(encoding="utf8")
    key = 'and device_type == "npu":'
    require(source.count(key) == 1, key)
    source = source.replace(key, 'and device_type == "cpu":')
    flags = dict(SIDE_AUDIT="0", SIDE_BOUND="2", SIDE_STREAM="1", PROGRESS="0",
                 INTEGRAL="0", REUSE_READY="0", DEMAND="0", SCRATCH="0", EPOCH="0",
                 RETIRE="0", FIRST_NODE="0", PRIVATE=str(int(arm in ('p', 'j'))),
                 PREFIX=str(int(arm in ('f', 'j'))))
    if conflict:
        flags[conflict] = "1"
    with patch.dict("os.environ", {"TORCH_NPU_CKPT_" + k: v for k, v in flags.items()}):
        exec(compile(source, c.__file__, "exec"), c.__dict__)
    c._infer_device_type = lambda *args: "cpu"
    c._get_device_module = lambda kind: device
    c._npu_ckpt_audit = True  # count in process, without registering an atexit handler

    def protect(x, stream):
        device.trace.append(("protect", stream.name, x.data_ptr()))

    with patch.object(torch.Tensor, "record_stream", protect):
        yield c, device
    clean(c)
    require(device.current_stream() == device.default_stream(), "leaked stream")
    require(not torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.Python),
            "stale Python dispatch key")


def chronology(c, device):
    # Isolate the scheduling helper. A passive lower mode records the point at
    # which actual CPU operators run; external modes are rejected by checkpoint.
    from torch.utils._python_dispatch import TorchDispatchMode

    trace = device.trace
    trace.clear()

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            trace.append(("op", str(func), device.current_stream().name))
            return func(*args, **(kwargs or {}))

    b = c._IntBranch(device.default, device)
    x = torch.arange(8, dtype=torch.float32, requires_grad=True)
    flat = torch.arange(7, -1, -1).view(-1)
    with Watch(), b:
        scores = x.bfloat16()
        order = flat.float().argsort()
        mark = b.window.prefix
        out = scores.new_zeros(8, dtype=torch.float32)
        ones = torch.ones_like(flat, dtype=torch.float32)
        out.scatter_add_(0, flat, ones)
        grouped = x.index_select(0, order // 2)
        require(b.window.active and len(b.window.slots) == 2, trace)
        totals = out.cumsum(0)
        require(not b.window.active and not b.window.slots, trace)
    b.join()
    side = b.side.name
    def at(*event):
        require(trace.count(event) == 1, (event, trace))
        return trace.index(event)
    require(mark.stream == "origin" and trace[mark.sequence-1] == ("record", "origin"), trace)
    require(mark.sequence-1 < at("op", "aten.sort.default", "origin")
            < at("wait", side, "origin", mark.sequence)
            < at("protect", side, scores.data_ptr())
            < at("op", "aten.new_zeros.default", side)
            < at("protect", side, flat.data_ptr())
            < at("op", "aten.ones_like.default", side)
            < at("op", "aten.scatter_add_.default", side)
            < at("op", "aten.index_select.default", "origin")
            < at("record", side), trace)
    publication = at("wait", "origin", side, at("record", side) + 1)
    for tensor in (out, ones):
        require(publication < at("protect", "origin", tensor.data_ptr())
                < at("op", "aten.cumsum.default", "origin"), trace)
    torch.testing.assert_close(totals, torch.arange(1., 9.))
    torch.testing.assert_close(grouped, (flat // 2).float())
    print("CPU_PREFIX_ORDER_OK", flush=True)


def invalidation(c, device):
    """Conflicts which cannot be inferred from a tensor's version alone."""
    import warnings

    x = torch.arange(8, dtype=torch.float32, requires_grad=True)
    flat = torch.arange(7, -1, -1)
    extra = torch.arange(16)
    extra_values = torch.ones(16)
    for kind in ("data_write", "out_resize", "dynamic", "stream"):
        trace = device.trace
        trace.clear()
        b = c._IntBranch(device.default, device)
        before = dict(c._npu_ckpt_counts)
        with b:
            scores = x.bfloat16()
            flat.float().argsort()
            require(b.window.armed, kind)
            if kind == "data_write":
                version = flat._version
                flat.data.add_(0)
                require(flat._version == version and not b.window.armed, kind)
            y = scores.new_zeros(8, dtype=torch.float32)
            require(b.window.active == (kind != "data_write"), kind)
            original = y.data_ptr()
            if kind == "out_resize":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    torch.index_select(extra_values, 0, extra, out=y)
                require(y.shape == (16,), kind)
            elif kind == "dynamic":
                torch.nonzero(extra)
            elif kind == "stream":
                with device.stream(device.Stream(device.default.device)):
                    extra.clone()
                require(b.disabled and ("sync", b.side.name) in trace, (kind, trace))
            require(not b.window.active and not b.window.slots, kind)
        b.join()
        count = delta(c, before)
        activated = int(kind != "data_write")
        require(count.get("integer_prefix_factory", 0)
                == count.get("integer_prefix_join", 0) == activated
                and count.get("integer_prefix_write", 0) == 0, (kind, count))
        require(trace.count(("protect", "origin", original)) == activated, (kind, trace))
        clean(c)
        print("CPU_PREFIX_INVALIDATE_OK", kind, flush=True)


def cleanup(c, device):
    """Force failures before and after issuing work. Keep exceptions alive."""
    class Injected(Exception):
        pass

    held = []
    for case in ("source_wait", "register_input", "record", "wait", "register_output", "rebind"):
        def fail(*args, **kwargs):
            raise Injected(case)

        trace = device.trace
        trace.clear()
        b = c._IntBranch(device.default, device)
        x = torch.arange(8, dtype=torch.float32, requires_grad=True)
        index = torch.arange(7, -1, -1)
        replacement = torch.ones(8)
        with b:
            scores = x.bfloat16()
            index.float().argsort()
            require(b.window.armed, case)
            try:
                if case in ("source_wait", "register_input"):
                    target = ((b.side, "wait_event") if case == "source_wait"
                              else (torch.Tensor, "record_stream"))
                    with patch.object(*target, fail):
                        scores.new_zeros(8, dtype=torch.float32)
                else:
                    y = scores.new_zeros(8, dtype=torch.float32)
                    original = y.data_ptr()
                    require(b.window.active, case)
                    if case == "rebind":
                        # Simulate a rebind in the CPU test only. The original
                        # allocation must be registered even if y has changed.
                        with torch._C._DisableTorchDispatch():
                            y.data = replacement
                        require(original != y.data_ptr(), case)
                        b.join()
                        require(("protect", "origin", original) in trace
                                and ("protect", "origin", y.data_ptr()) not in trace, trace)
                    else:
                        target = {"record": (b.side, "record_event"),
                                  "wait": (device.default, "wait_event"),
                                  "register_output": (torch.Tensor, "record_stream")}[case]
                        with patch.object(*target, fail):
                            b.join()
            except Injected as exc:
                require(str(exc) == case and case != "rebind", exc)
                held.append(exc)
                require(("sync", b.side.name) in trace, (case, trace))
            else:
                require(case == "rebind", (case, trace))
        size = len(trace)
        b.join()
        require(not b.window.active and not b.window.sources and not b.window.used
                and not b.window.slots and len(trace) == size and
                device.current_stream() == device.default, (case, trace))
        clean(c)
        print("CPU_PREFIX_CLEANUP_OK", case, flush=True)
    require(len(held) == 5, "missing injected failures")


def bounded(c, device, arm):
    for kind in (["float"] if arm == "f" else ["int"] if arm == "p" else ["float", "int"]):
        current = c._IntBranch(device.default, device)
        x = torch.arange(8, dtype=torch.float32, requires_grad=True)
        flat = torch.arange(7, -1, -1)
        before = dict(c._npu_ckpt_counts)
        with current:
            scores = x.bfloat16()
            order = flat.float().argsort()
            high = 0
            for _ in range(2000):
                if kind == "float":
                    tmp = scores.new_zeros(1, dtype=torch.float32)
                    high = max(high, len(current.window.slots))
                else:
                    tmp = torch.empty_like(order)
                    high = max(high, len(current._allocations))
            require(not current._allocations and
                    (current.window is None or not current.window.slots), kind)
        current.join()
        key = "integer_" + ("prefix" if kind == "float" else "private") + "_capacity"
        require(high == 8 and delta(c, before).get(key) == 1, (high, key))
        clean(c)
        print("CPU_BOUNDED_OK", arm, kind, high, flush=True)


if __name__ == "__main__":
    src = ROOT / "overlay/checkpoint_scratch.py"
    digest = sha256(src.read_bytes()).hexdigest()
    print("CPU_ONLY", platform.python_version(), torch.__version__, digest, flush=True)
    torch.manual_seed(1234)
    for conflict in ("INTEGRAL", "REUSE_READY", "DEMAND", "SCRATCH", "RETIRE", "EPOCH"):
        try:
            with load(src, "f", conflict):
                raise AssertionError("invalid options accepted")
        except ValueError as exc:
            require("prefix policy" in str(exc), exc)
            print("CPU_POLICY_REJECTED", conflict, flush=True)
    for arm in ARMS.values():
        with load(src, arm) as (c, device):
            exercise(c, torch.device("cpu"), arm, device)
            if arm in ("f", "j"):
                chronology(c, device)
                invalidation(c, device)
                cleanup(c, device)
            if arm != "b":
                bounded(c, device, arm)
    print("CPU_PREFIX_OK", flush=True)
