"""Build the saved-tensor-triggered overlay. Run from the demand runner root."""
import difflib
import hashlib
from pathlib import Path

SOURCE = Path("overlay/checkpoint_hardened.py")
TARGET = Path("overlay/checkpoint_demand.py")
BASELINE = "aa0f882bff285d6ad8e974a787972ff27ce37072816bac2296cb5395ad100c98"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def render():
    data = SOURCE.read_bytes()
    if sha(data) != BASELINE:
        raise ValueError(f"Unexpected source {sha(data)}")
    original = text = data.decode("utf-8")

    def edit(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(f"Expected one match for {old!r}")
        text = text.replace(old, new)

    edit('_int_types = {torch.int8,', '''_int_demand = _ckpt_os.getenv("TORCH_NPU_CKPT_DEMAND", "0") == "1"
_int_types = {torch.int8,''')
    edit("""        kw = kwargs or {}
        if self.disabled:""", """        if _npu_ckpt_audit:
            _int_count("visits")
        kw = kwargs or {}
        if self.disabled:""")
    edit("""@contextlib.contextmanager
def _int_scope(module, origin, versions):
    if not _int_enabled or versions is None:
        yield
        return
    branch = _IntBranch(origin, module)""", '''class _IntDemand:
    # Only the original forward pack hook may enter this frame's dispatch mode.
    # A saved tensor is a trigger, never a source record or a private allocation.
    def __init__(self, module, origin, stack):
        self.module, self.origin, self.stack = module, origin, stack
        self.thread = _ckpt_threading.get_ident()
        self.waiting = True
        self.branch = None

    def trigger(self, frame, x):
        if (not self.waiting or type(x) is not torch.Tensor or x.dtype not in _int_types
                or x.device != self.origin.device or x.requires_grad
                or x.layout != torch.strided or x.is_inference()):
            return
        self.waiting = False
        if (_ckpt_threading.get_ident() != self.thread
                or getattr(_npu_ckpt_tls, "parent", None) is not frame
                or getattr(frame, "_npu_ckpt_nested", False)
                or _ckpt_mode() is not None or torch.compiler.is_compiling()
                or torch.jit.is_tracing() or torch._C._current_graph_task_id() != -1
                or torch._C._dispatch_tls_is_dispatch_key_excluded(torch._C.DispatchKey.Python)
                or self.module.current_stream() != self.origin
                or self.module.is_current_stream_capturing()):
            _int_count("demand_fallback")
            return
        branch = _IntBranch(self.origin, self.module)
        if branch.disabled:
            _int_count("demand_fallback")
            return
        self.branch = self.stack.enter_context(branch)
        _int_count("demand_activated")

    def nested(self):
        # Retire the outer branch for the rest of this frame. Keep mode stack
        # ownership with its ExitStack, including when a nested forward raises.
        if self.waiting:
            self.waiting = False
            _int_count("demand_fallback")
        elif self.branch is not None and not self.branch.disabled:
            self.branch.disabled = True
            self.branch.join()
            self.branch.produced.clear()
            _int_count("demand_fallback")


@contextlib.contextmanager
def _int_scope(module, origin, versions, frame):
    if not _int_enabled or versions is None:
        if _int_enabled and _int_demand:
            _int_count("demand_fallback")
        yield
        return
    if _int_demand:
        stack = contextlib.ExitStack()
        state = frame._npu_ckpt_demand = _IntDemand(module, origin, stack)
        try:
            with stack:
                yield
        finally:
            frame._npu_ckpt_demand = None
            if state.branch is not None:
                state.branch.join()
            elif state.waiting:
                _int_count("demand_inactive")
        return
    branch = _IntBranch(origin, module)''')
    edit('        parent._npu_ckpt_nested = True', '''        parent._npu_ckpt_nested = True
        if _int_demand:
            outer = getattr(parent, "_npu_ckpt_demand", None)
            if outer is not None:
                outer.nested()''')
    edit("""                or module.is_current_stream_capturing()):
            yield
            return
        origin = module.current_stream()
        if origin != module.default_stream():
            yield
            return""", """                or module.is_current_stream_capturing()):
            if _int_enabled and _int_demand:
                _int_count("demand_fallback")
            yield
            return
        origin = module.current_stream()
        if origin != module.default_stream():
            if _int_enabled and _int_demand:
                _int_count("demand_fallback")
            yield
            return""")
    edit("        with _int_scope(module, origin, versions):",
         "        with _int_scope(module, origin, versions, frame):")
    edit("""                    frame.x_metadatas.append(frame.metadata_fn(x))
            return holder""", """                    frame.x_metadatas.append(frame.metadata_fn(x))
            if _int_demand:
                state = getattr(frame, "_npu_ckpt_demand", None)
                if state is not None and state.waiting:
                    state.trigger(frame, x)
            return holder""")
    compile(text, str(TARGET), "exec")
    return original, text


if __name__ == "__main__":
    before, after = render()
    patch = difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                 "a/torch/utils/checkpoint.py", "b/torch/utils/checkpoint.py")
    for path, data in ((TARGET, after.encode()), (Path("dev/demand.patch"), "".join(patch).encode())):
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        print(sha(data), path.as_posix())
