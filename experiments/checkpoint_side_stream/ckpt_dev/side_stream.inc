# Opt in only for pure eager non-reentrant checkpoint regions whose non-argument
# dependencies are immutable until backward is complete. A side stream changes
# device scheduling, never when Python invokes recomputation.
import os as _ckpt_os
import threading as _ckpt_threading
import functools as _ckpt_functools
from torch.utils._pytree import tree_leaves as _ckpt_leaves
from torch.utils._python_dispatch import _get_current_dispatch_mode as _ckpt_mode

_npu_ckpt_enable = _ckpt_os.getenv("TORCH_NPU_CKPT_SIDE_STREAM", "0") == "1"
_npu_ckpt_audit = _ckpt_os.getenv("TORCH_NPU_CKPT_SIDE_AUDIT", "0") == "1"
_npu_ckpt_tls = _ckpt_threading.local()
_npu_ckpt_counts = defaultdict(int)


if _npu_ckpt_audit:
    import atexit as _ckpt_atexit
    import json as _ckpt_json
    import sys as _ckpt_sys

    @_ckpt_atexit.register
    def _npu_ckpt_report():
        if _npu_ckpt_counts:
            summary = dict(_npu_ckpt_counts, rank=_ckpt_os.getenv("RANK"),
                           pid=_ckpt_os.getpid(), enabled=_npu_ckpt_enable, file=__file__)
            print("NPU_CKPT_SIDE " + _ckpt_json.dumps(summary, sort_keys=True),
                  file=_ckpt_sys.stderr, flush=True)


def _npu_ckpt_inputs(fn, inputs):
    # A partial can bind tensor args the non-reentrant input saver does not see.
    roots = [inputs]
    while isinstance(fn, _ckpt_functools.partial):
        roots.extend((fn.args, fn.keywords))
        fn = fn.func
    return [x for x in _ckpt_leaves(roots) if isinstance(x, torch.Tensor)]


def _npu_ckpt_versions(tensors, device):
    if not tensors or any(type(x) not in (torch.Tensor, torch.nn.Parameter)
                          or x.device != device or x.layout != torch.strided
                          or x.is_inference() for x in tensors):
        return None
    return tuple((x.data_ptr(), x._version, x.dtype, x.shape, x.stride()) for x in tensors)


class _NpuCheckpointTicket:
    def __init__(self, module, origin, fn, versions):
        self.module = module
        self.origin = origin
        self.fn = fn
        self.versions = versions
        self.ready = origin.record_event()
        self.gid = None
        self.done = None

    def consume(self, tensor):
        if tensor.device.type == "cpu":
            return
        if tensor.device != self.origin.device or tensor.layout != torch.strided:
            raise CheckpointError("Unsupported device or layout in NPU checkpoint replay")
        stream = self.module.current_stream(self.origin.device)
        if stream != self.origin:
            # A secondary consumer must observe the same replay completion.
            stream.wait_event(self.done)
        tensor.record_stream(stream)
        if _npu_ckpt_audit:
            _npu_ckpt_counts["unpack_record"] += 1


@contextlib.contextmanager
def _npu_ckpt_frame(frame, fn, args, kwargs, context_fn, preserve_rng_state, module):
    parent = getattr(_npu_ckpt_tls, "parent", None)
    if parent is not None:
        parent._npu_ckpt_nested = True
    _npu_ckpt_tls.parent = frame
    try:
        if (parent is not None or context_fn is not noop_context_fn
                or not preserve_rng_state or not frame.early_stop
                or frame.unpack_error_cb is not None or not module.is_initialized()
                or _ckpt_mode() is not None or torch.compiler.is_compiling()
                or torch.jit.is_tracing() or torch._C._current_graph_task_id() != -1
                or not hasattr(module, "is_current_stream_capturing")
                or module.is_current_stream_capturing()):
            yield
            return
        origin = module.current_stream()
        if origin != module.default_stream():
            yield
            return
        versions = _npu_ckpt_versions(_npu_ckpt_inputs(fn, (kwargs, *args)), origin.device)
        yield
        if (versions is not None and frame.weak_holders
                and not getattr(frame, "_npu_ckpt_nested", False)
                and module.current_stream() == origin
                and not module.is_current_stream_capturing()):
            frame._npu_ckpt_ticket = _NpuCheckpointTicket(module, origin, fn, versions)
            if _npu_ckpt_audit:
                _npu_ckpt_counts["ready"] += 1
    finally:
        _npu_ckpt_tls.parent = parent


@contextlib.contextmanager
def _npu_ckpt_replay(frame, gid, args):
    ticket = getattr(frame, "_npu_ckpt_ticket", None)
    reason = None
    if not _npu_ckpt_enable:
        reason = "disabled"
    elif ticket is None or not frame.forward_completed:
        reason = "no_ticket"
    elif (ticket.gid is not None or not isinstance(gid, int) or gid < 0
          or gid != torch._C._current_graph_task_id() or torch.is_grad_enabled()
          or _ckpt_mode() is not None or getattr(_npu_ckpt_tls, "active", False)):
        reason = "graph"
    else:
        module, origin = ticket.module, ticket.origin
        tensors = _npu_ckpt_inputs(ticket.fn, args)
        if module.current_stream() != origin or module.is_current_stream_capturing():
            reason = "stream"
        elif _npu_ckpt_versions(tensors, origin.device) != ticket.versions:
            reason = "inputs"
        else:
            # A single auxiliary stream per worker and device. No new CPU thread.
            streams = getattr(_npu_ckpt_tls, "streams", None)
            if streams is None:
                streams = _npu_ckpt_tls.streams = {}
            side = streams.get(origin.device)
            if side is None:
                side = streams[origin.device] = module.Stream(device=origin.device)
            if side == origin:
                reason = "same_stream"
    if reason is not None:
        if _npu_ckpt_audit:
            _npu_ckpt_counts["fallback_" + reason] += 1
        yield
        return

    # Saved input dependencies were complete at the end of forward. Waiting on
    # the current backward tail instead would serialize the two device streams.
    ticket.gid = gid
    _npu_ckpt_tls.active = True
    try:
        side.wait_event(ticket.ready)
        for tensor in tensors:
            tensor.record_stream(side)
        if _npu_ckpt_audit:
            _npu_ckpt_counts["replay"] += 1
            _npu_ckpt_counts["input_record"] += len(tensors)
        try:
            with module.stream(side):
                yield
        finally:
            # Join on success, checkpoint early stop and arbitrary user errors.
            # Once started, never fall back by re-running the callable.
            try:
                ticket.done = side.record_event()
                origin.wait_event(ticket.done)
            except Exception:
                side.synchronize()
                raise
            if _npu_ckpt_audit:
                _npu_ckpt_counts["joined"] += 1
    finally:
        _npu_ckpt_tls.active = False
