"""Real CPU autograd, checkpoint and dispatch. Stream calls are recorded stubs."""
import contextlib
import json
import platform
import sys
import types
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode as current

from build_demand import BASELINE, TARGET, render, sha
from demand_cases import exercise, require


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
                    TORCH_NPU_CKPT_INTEGRAL="1", TORCH_NPU_CKPT_REUSE_READY=str(int(reuse)),
                    TORCH_NPU_CKPT_DEMAND=str(int(demand))):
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


def check_all(c, sample):
    # Check the visit metric independently at the Python function boundary.
    code = c._IntBranch.__torch_dispatch__.__code__
    visits = 0

    def count(frame, event, arg):
        nonlocal visits
        if event == "call" and frame.f_code is code:
            visits += 1

    old = sys.getprofile()
    start = c._npu_ckpt_counts.get("integer_visits", 0)
    try:
        sys.setprofile(count)
        reports = exercise(c, sample, f"demand_{int(c._int_demand)}")
    finally:
        sys.setprofile(old)
    actual = c._npu_ckpt_counts.get("integer_visits", 0) - start
    require(actual == visits, (actual, visits))
    emit(case="visits", demand=c._int_demand, function_entries=visits, audit=actual)
    return reports


def scatter_trial(source, demand, reuse):
    def fn(t):
        a = t + t
        values, _ = a.sort()
        order = t.argsort()
        y = t.index_select(0, order // 2)
        inv = torch.empty_like(order)
        inv.scatter_(0, order, torch.arange(order.numel(), device=order.device))
        return y + t.index_select(0, inv) + values

    with load(source, demand, reuse) as (c, device):
        x = torch.arange(256, 0, -1, dtype=torch.float32, requires_grad=True)
        ref = x.detach().clone().requires_grad_(True)
        expected = fn(ref)
        expected.sum().backward()
        value = c.checkpoint(fn, x, use_reentrant=False)
        value.sum().backward()
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)
        counts = dict(c._npu_ckpt_counts)
        for name, target in dict(calls=4, input=2, join=2, wait=2-int(reuse), reuse=int(reuse)).items():
            require(counts.get("integer_" + name, 0) == target, counts)
        require(device.trace.count(("protect", "side_1")) == 2, device.trace)
        return counts, device.trace


def guard_trials(c, d, sample):
    def run(name, fn, fallback=True):
        before = dict(c._npu_ckpt_counts)
        out = c.checkpoint(fn, sample, use_reentrant=False)
        torch.testing.assert_close(out, fn(sample), rtol=0, atol=0)
        clean(c)
        diff = {k: v - before.get(k, 0) for k, v in c._npu_ckpt_counts.items() if v != before.get(k, 0)}
        if fallback:
            require(diff.get("integer_demand_fallback") == 1 and not diff.get("integer_frames"), diff)
        emit(case=name, counts=diff)
        return diff

    def excluded(t):
        with torch._C._DisableTorchDispatch():
            return t.sort().values

    def switched(t):
        with d.stream(Stream(d, "other")):
            return t.sort().values

    def capture(t):
        d.capture = True
        try:
            return t.sort().values
        finally:
            d.capture = False

    def mid_call(t):
        # The index is saved before this CPU kernel calls resize_ internally.
        # Inspect the existing metadata fallback, never skip its guard.
        i = torch.arange(t.numel(), device=t.device)
        return t.index_select(0, i)

    for fn in (excluded, switched, capture):
        run(fn.__name__, fn)
    with d.stream(Stream(d, "other")):
        run("nondefault_entry", lambda t: t.sort().values)
    mid = run("mid_call", mid_call, False)
    require(mid.get("integer_demand_activated") == 1, mid)
    require(mid.get("integer_rebind_fallback", 0) in (0, 1), mid)


if __name__ == "__main__":
    baseline, candidate = render()
    require(candidate.encode() == TARGET.read_bytes(), "regenerate the candidate first")
    emit(baseline=BASELINE, candidate=sha(candidate.encode()), python=platform.python_version(),
         torch=torch.__version__, device="cpu_with_stream_stubs")
    sample = torch.arange(256, 0, -1, dtype=torch.float32, requires_grad=True)
    for demand in (False, True):
        with load(candidate, demand) as (c, device):
            check_all(c, sample)
            if demand:
                guard_trials(c, device, sample)
    for reuse in (False, True):
        historical, old_trace = scatter_trial(baseline, False, reuse)
        eager, trace = scatter_trial(candidate, False, reuse)
        triggered, _ = scatter_trial(candidate, True, reuse)
        visits = eager.pop("integer_visits")
        require(eager == historical and trace == old_trace, (historical, eager, old_trace, trace))
        require(triggered.get("integer_demand_activated") == 1, triggered)
        require(triggered["integer_visits"] < visits, triggered)
        emit(case="scatter", reuse=reuse, same_eager_counters_and_stub_trace=True,
             eager_visits=visits, triggered_counts=triggered)
    print("CPU_DEMAND_OK")
