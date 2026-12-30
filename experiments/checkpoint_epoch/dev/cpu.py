"""Use real PyTorch CPU checkpoint, dispatch and gradients with stream stubs."""
import contextlib
from hashlib import sha256
from pathlib import Path
import platform
import types
from unittest.mock import patch
import warnings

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
                    TORCH_NPU_CKPT_SCRATCH=str(int(arm != "b")),
                    TORCH_NPU_CKPT_EPOCH=str(int(arm == "t"))):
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


def legacy():
    old = ROOT.parent / "Qwen3-MoE-Infra67-scratch/overlay/checkpoint_scratch.py"
    if not old.exists():
        print("LEGACY_SOURCE_ABSENT", flush=True)
        return
    digest = sha256(old.read_bytes()).hexdigest()
    require(digest == "01e9ff777eea58792da870f71902aaa567e3c27dd42f1fd09697ef9ee2a69e48",
            digest)
    with load(old, "s") as (c, d):
        src = torch.arange(4096, dtype=torch.float32)
        idx = torch.arange(4096)
        branch = c._IntBranch(d.default, d)
        with warnings.catch_warnings(record=True), branch:
            out = torch.zeros(1)
            before = (c._int_key(out), out.data_ptr())
            result = torch.index_select(src, 0, idx, out=out)
            after = (c._int_key(out), out.data_ptr())
            same = c._int_same(out, result)
            _ = out.sum()
        branch.join()
        require(c._npu_ckpt_counts["integer_scratch_write"] == 1 and same and
                before[0] == after[0] and before[1] != after[1], "legacy out= missed")
        require(("protect", branch.side.name, before[1]) in d.trace and
                ("protect", "origin", after[1]) not in d.trace, "legacy registration changed")
        torch.testing.assert_close(result, src, rtol=0, atol=0)
        print("LEGACY_CPU_EXPECTED_FAILURE", digest, "same_storage_changed_ptr",
              "new_block_not_registered", flush=True)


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


if __name__ == "__main__":
    src = ROOT / "overlay/checkpoint_scratch.py"
    print("CPU_ONLY", platform.python_version(), torch.__version__,
          sha256(src.read_bytes()).hexdigest(), flush=True)
    torch.manual_seed(1234)
    legacy()
    for arm in ("b", "s", "t"):
        with load(src, arm) as (c, device):
            sample = torch.arange(256, 0, -1, dtype=torch.float32, requires_grad=True)
            exercise(c, sample, arm, device)
            print("CPU_TRACE", arm, {k: sum(x[0] == k for x in device.trace)
                                    for k in ("record", "wait", "protect", "sync")}, flush=True)
            if arm != "b":
                storage(c, device, arm)
    print("CPU_EPOCH_OK", flush=True)
