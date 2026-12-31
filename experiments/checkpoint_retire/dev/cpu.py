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
def load(src, arm):
    c = types.ModuleType("checkpoint_cpu")
    c.__file__ = "in_memory_checkpoint.py"
    device = Device()
    source = src.read_text(encoding="utf8")
    key = 'and device_type == "npu":'
    require(source.count(key) == 1, key)
    source = source.replace(key, 'and device_type == "cpu":')
    with patch.dict("os.environ", TORCH_NPU_CKPT_SIDE_AUDIT="0", TORCH_NPU_CKPT_SIDE_BOUND="2",
                    TORCH_NPU_CKPT_SIDE_STREAM="1", TORCH_NPU_CKPT_PROGRESS="0",
                    TORCH_NPU_CKPT_INTEGRAL="0", TORCH_NPU_CKPT_REUSE_READY="0",
                    TORCH_NPU_CKPT_DEMAND="0", TORCH_NPU_HCCL_STAGE_INPUT="1",
                    TORCH_NPU_CKPT_SCRATCH=str(int(arm not in ("b", "no_scratch"))),
                    TORCH_NPU_CKPT_EPOCH=str(int(arm == "epoch_conflict")),
                    TORCH_NPU_CKPT_RETIRE=str(int(arm in ("u", "epoch_conflict", "no_scratch")))):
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


def storage(c, d, arm):
    # Exercise the two independent defenses even though normal out= schemas
    # cannot reach _issue_write. No raw storage mutation runs on the NPU.
    for variant in ("before", "inside", "raised"):
        branch = c._IntBranch(d.default, d)
        idx = torch.arange(256)
        src = torch.ones(256)
        with branch:
            target = torch.zeros(256)
        require(c._int_key(target) in branch.fresh, "missing identity snapshot")
        if variant == "before":
            target.untyped_storage().resize_(8192)
            start = c._npu_ckpt_counts["integer_scratch_write"]
            with branch:
                target.scatter_add_(0, idx, src)
            require(start == c._npu_ckpt_counts["integer_scratch_write"], "stale identity")
            torch.testing.assert_close(target, src, rtol=0, atol=0)
        else:
            def reallocate():
                target.resize_(4096)
                if variant == "raised":
                    raise ZeroDivisionError
                return target

            d.trace.clear()
            try:
                branch._issue_write(reallocate, (), {}, target, [target], [c._int_key(target)])
            except ZeroDivisionError:
                require(variant == "raised", variant)
            else:
                require(variant == "inside", variant)
            require(branch.disabled and ("sync", branch.side.name) in d.trace and
                    ("protect", "origin", target.data_ptr()) in d.trace, (variant, d.trace))
        require(not (branch.private or branch.protected or branch._allocations), "pending storage")
        print("CPU_STORAGE_OK", arm, variant, flush=True)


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


def trace_check(c, d, sample):
    from cases import op
    d.trace.clear()
    before = dict(c._npu_ckpt_counts)
    x = sample.detach().clone().requires_grad_(True)
    result = c.checkpoint(lambda t: op(t, "regular"), x, use_reentrant=False)
    result.sum().backward()
    visits = c._npu_ckpt_counts["integer_visits"] - before.get("integer_visits", 0)
    # Compare action order and stream identity, excluding cross-run addresses.
    actions = [item[:2] if item[0] == "protect" else item for item in d.trace]
    return visits, actions


if __name__ == "__main__":
    src = ROOT / "overlay/checkpoint_scratch.py"
    digest = sha256(src.read_bytes()).hexdigest()
    require(digest == "09040d6d94e3739ffef30763c009db80c18ae10e5340cdb1347623d0e2c28c71", digest)
    print("CPU_ONLY", platform.python_version(), torch.__version__, digest, flush=True)
    torch.manual_seed(1234)
    for invalid in ("no_scratch", "epoch_conflict"):
        try:
            with load(src, invalid):
                raise AssertionError("invalid options accepted")
        except ValueError as exc:
            require(str(exc) == "Checkpoint retirement requires SCRATCH=1 and EPOCH=0", invalid)
            print("CPU_POLICY_REJECTED", invalid, flush=True)
    traces = {}
    for arm in ("b", "s", "u"):
        with load(src, arm) as (c, device):
            sample = torch.arange(256, 0, -1, dtype=torch.float32, requires_grad=True)
            exercise(c, sample, arm, device)
            if arm != "b":
                storage(c, device, arm)
                if arm == "u":
                    hazards(c, device)
                traces[arm] = trace_check(c, device, sample)
    require(traces["s"][0] > traces["u"][0] and traces["s"][1] == traces["u"][1], traces)
    print("CPU_REGULAR", traces, flush=True)
    print("CPU_RETIRE_OK", flush=True)
