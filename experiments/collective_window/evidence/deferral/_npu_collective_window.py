"""Prototype for a single NPU submitting thread. No work is elided.

Imports at module load are limited to the standard library: autograd.profiler
can be imported before the backend has even been initialized.
"""
from collections import Counter
from functools import wraps
from inspect import signature
from threading import local
from weakref import ref
import os

enabled = os.environ.get("TORCH_NPU_COLLECTIVE_WINDOW") == "1"
audit = os.environ.get("TORCH_NPU_WINDOW_AUDIT") == "1"
tls = local()
stats = Counter()
_SEQ = None


def hit(reason):
    if audit:
        stats[reason] += 1


def enter():
    if enabled:
        tls.scope = [getattr(tls, "scope", None), None]


def leave(exc_type, exc, tb):
    if not enabled:
        return
    outer, mode = tls.scope
    tls.scope = outer
    if mode is not None:
        mode.__exit__(exc_type, exc, tb)
        hit("closed")


def generation():
    global _SEQ
    if _SEQ is None:
        import ctypes
        import torch_npu
        lib = os.path.join(os.path.dirname(torch_npu.__file__), "lib", "libtorch_npu.so")
        query = ctypes.PyDLL(lib).torch_npu_submission_generation
        query.argtypes = ()
        query.restype = ctypes.c_uint64
        _SEQ = query
    return _SEQ()


def storage_info(t, device, communication=False):
    import torch
    if (type(t) is not torch.Tensor or t.device != device or t.layout != torch.strided or
            t.is_nested or t.is_quantized or t.is_conj() or t.is_neg() or t.is_inference() or
            (t.requires_grad and (not communication or torch.is_grad_enabled())) or
            not t.is_contiguous() or not t.numel()):
        return None
    if device.type == "npu":
        import torch_npu
        if torch_npu.get_npu_format(t) not in (0, 2):
            return None
    s = t.untyped_storage()
    begin = s.data_ptr()
    used = t.numel() * t.element_size()
    if not begin or t.storage_offset() * t.element_size() + used > s.nbytes():
        return None
    return (s._cdata, begin, begin + s.nbytes(), t.data_ptr(), used, t.dtype, tuple(t.size()), tuple(t.stride()))


def independent(current, buffers):
    return all(current[0] != b[0] and (current[2] <= b[1] or b[2] <= current[1]) for b in buffers)


def payload(args, kw, device):
    # Accept only eager, deterministic in-place ATen schemas. No additional
    # tensors, tensor lists, generators, metadata changes or external backends.
    import torch
    if not args or any(type(v) not in (bool, int, float, complex)
                       for v in (*args[1:], *kw.values())):
        return
    x = args[0]
    meta = storage_info(x, device)
    if not meta or x._is_view() or meta[1] != meta[3] or meta[4] != meta[2]-meta[1]:
        return
    if meta[4] < (64 << 20) or x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return
    return x, meta


def supported(fn):
    import torch
    schema = fn._schema
    if not schema.name.startswith("aten::") or not schema.is_mutable:
        return False
    if any(v in fn.tags for v in (torch.Tag.inplace_view, torch.Tag.nondeterministic_seeded,
                                  torch.Tag.nondeterministic_bitwise)):
        return False
    if len(schema.returns) != 1 or not schema.arguments:
        return False
    arg, ret = schema.arguments[0], schema.returns[0]
    if str(arg.type) != "Tensor" or str(ret.type) != "Tensor":
        return False
    a, b = arg.alias_info, ret.alias_info
    if not a or not b or not a.is_write or not b.is_write or a.before_set != b.after_set:
        return False
    if any(v.alias_info or str(v.type) not in ("number", "int", "float", "bool") for v in schema.arguments[1:]):
        return False
    # Reviewed pure storage mutations; schema alone cannot guarantee no
    # side effects or external stream usage. Keep native implementations.
    return schema.name in {"aten::zero_", "aten::fill_", "aten::abs_", "aten::neg_",
                           "aten::relu_", "aten::clamp_", "aten::add_", "aten::mul_",
                           "aten::sub_", "aten::div_", "aten::sqrt_", "aten::square_"}


def prepare(device, buffers, backend, origin):
    # Retain only storage (never model tensors) across the communication.
    # A cold target is observed on the original stream. No pointer-only hits.
    held = {}
    for ident, weak in list(getattr(tls, "seen", {}).items()):
        x = weak()
        if x is None:
            tls.seen.pop(ident, None)
            continue
        info = storage_info(x, device)
        if info and independent(info, buffers):
            held[ident] = (weak, info, x.untyped_storage())
    side = None
    if held:
        pool = getattr(tls, "streams", None)
        if pool is None:
            tls.streams = pool = {}
        if device not in pool:
            pool[device] = backend.Stream(device=device)
        side = pool[device]
        if side == origin:
            return None
        side.wait_event(origin.record_event())
    return held, side


def install_mode(device, buffers, backend, origin, prepared):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    held, side = prepared

    class Window(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.done = False
            self.serial = generation()

        def stop(self, why):
            self.done = True
            held.clear()
            hit(why)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            if self.done:
                return func(*args, **kw)
            if (generation() != self.serial or backend.current_stream(device) != origin or
                    backend.is_current_stream_capturing() or torch._C._current_graph_task_id() != -1):
                self.stop("order_guard")
                return func(*args, **kw)
            choice = payload(args, kw, device) if supported(func) else None
            if choice is None:
                self.stop("other")
                return func(*args, **kw)
            x, info = choice
            if not independent(info, buffers):
                self.stop("alias")
                return func(*args, **kw)
            item = held.get(id(x))
            if side is None or item is None or item[0]() is not x or item[1] != info:
                if not hasattr(tls, "seen"):
                    tls.seen = {}
                if len(tls.seen) < 32:
                    tls.seen[id(x)] = ref(x)
                self.stop("cold")
                return func(*args, **kw)
            # All writes stay in original order. The original Work wait still
            # gates the caller. Join before returning control, even on error.
            x.record_stream(side)
            try:
                with backend.stream(side):
                    y = func(*args, **kw)
            except BaseException:
                self.stop("exception")
                side.synchronize()
                raise
            try:
                origin.wait_event(side.record_event())
            except BaseException:
                self.stop("join_error")
                side.synchronize()
                raise
            self.serial = generation()
            hit("moved")
            if audit:
                hit(str(func))
            if type(y) is not torch.Tensor or storage_info(y, device) != info:
                self.stop("unexpected")
            return y

    return Window()


def collective(fn):
    if not enabled:
        return fn
    sig = signature(fn)

    @wraps(fn)
    def wrap(*args, **kwargs):
        scope = getattr(tls, "scope", None)
        if scope is None or scope[1] is not None:
            return fn(*args, **kwargs)
        import torch
        import torch.distributed as dist
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        a = sig.bind(*args, **kwargs)
        a.apply_defaults()
        values = list(a.arguments.values())
        if (a.arguments.get("async_op") is not False or type(values[0]) is not torch.Tensor or
            values[0].device.type != "npu" or values[0].numel()*values[0].element_size() < (64 << 20) or
            torch._C._current_graph_task_id() != -1 or _get_current_dispatch_mode() is not None or
            torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_inference_mode_enabled() or
            os.environ.get("TASK_QUEUE_ENABLE") != "1" or os.environ.get("PER_STREAM_QUEUE") != "0" or
            os.environ.get("ASCEND_LAUNCH_BLOCKING", "0") != "0" or not dist.is_initialized()):
            return fn(*args, **kwargs)
        group = a.arguments.get("group") or dist.distributed_c10d._get_default_group()
        if dist.get_backend(group) != "hccl" or group in dist.distributed_c10d._world.pg_coalesce_state:
            return fn(*args, **kwargs)
        dev = values[0].device
        npu = torch.npu
        origin = npu.current_stream(dev)
        buffers = tuple(storage_info(x, dev, communication=True) for x in values[:2])
        if (not all(buffers) or dev.index != npu.current_device() or
                origin != npu.default_stream(dev) or npu.is_current_stream_capturing()):
            return fn(*args, **kwargs)
        previous = prepare(dev, buffers, npu, origin)
        result = fn(*args, **kwargs)
        if (result is not None or previous is None or scope is not tls.scope or
                scope[1] is not None or _get_current_dispatch_mode() is not None or
                npu.current_stream(dev) != origin or npu.is_current_stream_capturing()):
            return result
        mode = install_mode(dev, buffers, npu, origin, previous)
        mode.__enter__()
        scope[1] = mode
        hit("armed")
        return result
    return wrap


if audit:
    import atexit
    import json

    @atexit.register
    def report():
        print("NPU_WINDOW_AUDIT", os.environ.get("LOCAL_RANK"), json.dumps(dict(stats), sort_keys=True), flush=True)
