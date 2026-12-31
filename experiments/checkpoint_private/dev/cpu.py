"""Use real PyTorch CPU checkpoint, dispatch and gradients with stream stubs."""
import contextlib
from hashlib import sha256
from pathlib import Path
import platform
import types
from unittest.mock import patch


import torch

from cases import clean, exercise, require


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
                 RETIRE="0", FIRST_NODE="0", PRIVATE=str(int(arm == "p")))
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


def hazards(c, device):
    """Use the exact dispatcher and an isolated frame to induce exit failures."""
    class Other(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    class Injected(Exception):
        pass

    held = []
    for kind in ("unknown", "other", "thread", "capture", "exit", "wait", "register"):
        device.trace.clear()
        frame = types.SimpleNamespace()
        unrelated = torch.arange(8)
        before = c._npu_ckpt_counts.get("integer_retired", 0)
        with contextlib.ExitStack() as stack:
            parent = patch.object(c._npu_ckpt_tls, "parent", frame, create=True)
            with parent:
                state = c._IntDemand(device, device.default, stack)
                state.trigger(frame, unrelated)
                b = state.branch
                require(b is not None, kind)
                x = torch.arange(8)
                require(c._int_key(x) in b.private and b._allocations, kind)

                def still_held():
                    require(not b.disabled and c._ckpt_mode() is b and b._allocations,
                            ("unexpected early exit", kind))

                def fail(*args, **kw):
                    raise Injected(kind)

                def close_then_fail():
                    original_close()
                    fail()

                if kind == "unknown":
                    state.retire(frame, unrelated)
                    still_held()
                    with torch._C._DisableTorchDispatch():
                        shadow = x.detach()
                    require(c._int_key(x) == c._int_key(shadow) and
                            x._cdata != shadow._cdata, "missing alias")
                    state.retire(frame, shadow)
                    still_held()
                elif kind == "other":
                    with Other() as other:
                        state.retire(frame, x)
                        require(c._ckpt_mode() is other, "popped another mode")
                    still_held()
                elif kind == "thread":
                    with patch.object(state, "thread", -1):
                        state.retire(frame, x)
                    still_held()
                elif kind == "capture":
                    with patch.object(device, "is_current_stream_capturing", return_value=True):
                        state.retire(frame, x)
                    still_held()
                original_close = stack.close
                injection = {
                    "exit": patch.object(stack, "close", close_then_fail),
                    "wait": patch.object(device.default, "wait_event", fail),
                    "register": patch.object(torch.Tensor, "record_stream", fail),
                }.get(kind, contextlib.nullcontext())
                with injection:
                    try:
                        state.retire(frame, x)
                    except Injected as exc:
                        require(str(exc) == kind, exc)
                        held.append(exc)
                        if kind in ("wait", "register"):
                            require(("sync", b.side.name) in device.trace, device.trace)
                        else:
                            require(kind == "exit" and
                                    ("protect", "origin", x.data_ptr()) in device.trace,
                                    device.trace)
                    else:
                        require(kind not in ("exit", "wait", "register"), kind)
                require(c._ckpt_mode() is None and b.disabled and not b.private and
                        not b.protected and not b._allocations, "incomplete retirement")
                expected = int(kind not in ("exit", "wait", "register"))
                require(c._npu_ckpt_counts.get("integer_retired", 0) == before + expected, kind)
                trace_len = len(device.trace)
                state.retire(frame, x)
                b.join()
                require(len(device.trace) == trace_len, "non-idempotent cleanup")
        clean(c)
        print("CPU_EXIT_GUARD_OK", kind, flush=True)
    require(len(held) == 3, "missing exit failures")



def storage(c, d):
    from cases import delta
    # A writable out= parameter is not an in-place private self argument.
    branch = c._IntBranch(d.default, d)
    before = dict(c._npu_ckpt_counts)
    with branch:
        x = torch.arange(8)
        y = torch.arange(8)
        out = torch.arange(8)
        torch.index_select(x, 0, y, out=out)
        require(not branch.private and not branch._allocations, "out= did not join")
    counts = delta(c, before)
    require(counts["integer_calls"] == 3 and counts["integer_join"] == 1, counts)
    torch.testing.assert_close(out, x)
    print("CPU_STORAGE_OK out", flush=True)
    # Force a CPU-only rebind. The original storage must still be registered.
    # This exercises cleanup and does not permit untracked accesses in training.
    replacement = torch.arange(8)
    frame = types.SimpleNamespace()
    with contextlib.ExitStack() as stack, patch.object(c._npu_ckpt_tls, "parent", frame, create=True):
        state = c._IntDemand(d, d.default, stack)
        state.trigger(frame, replacement)
        x = torch.arange(8)
        original = x.data_ptr()
        with torch._C._DisableTorchDispatch():
            x.data = replacement
        require(original != x.data_ptr(), "rebind failed")
        state.retire(frame, x)
        require(c._ckpt_mode() is state.branch and not state.branch.disabled,
                "rebound tensor retired")
        stack.close()
        d.trace.clear()
        state.branch.join()
        require(("protect", "origin", original) in d.trace and
                ("protect", "origin", x.data_ptr()) not in d.trace, d.trace)
    clean(c)
    print("CPU_STORAGE_OK rebind", flush=True)


if __name__ == "__main__":
    src = ROOT / "overlay/checkpoint_scratch.py"
    digest = sha256(src.read_bytes()).hexdigest()
    print("CPU_ONLY", platform.python_version(), torch.__version__, digest, flush=True)
    torch.manual_seed(1234)
    for conflict in ("INTEGRAL", "REUSE_READY", "DEMAND", "SCRATCH", "RETIRE", "EPOCH"):
        try:
            with load(src, "p", conflict):
                raise AssertionError("invalid options accepted")
        except ValueError as exc:
            require("Private factory scheduling" in str(exc), exc)
            print("CPU_POLICY_REJECTED", conflict, flush=True)
    for arm in ("b", "p"):
        with load(src, arm) as (c, device):
            exercise(c, torch.device("cpu"), arm, device)
            if arm == "p":
                hazards(c, device)
                storage(c, device)
    print("CPU_PRIVATE_OK", flush=True)
