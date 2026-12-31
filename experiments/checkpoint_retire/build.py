"""Generate an opt-in PyTorch checkpoint overlay from the measured, repaired S."""
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = "a7572a1713b0a4e1a7bc2f9cad78c43952f223c17343ffa083ca6e20f429006e"
source = (Path(sys.argv[1]) if len(sys.argv) == 2 else
          ROOT.parent / "Qwen3-MoE-Infra67-epoch/overlay/checkpoint_scratch.py")
data = source.read_bytes()
if sha256(data).hexdigest() != BASE:
    raise ValueError("Expected the repaired S used in the epoch BS comparison")
base = data.decode("utf8")


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected checkpoint source: " + old)
    return text.replace(old, new)


def emit(name, contents):
    dest = ROOT / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists() and dest.read_bytes() != contents:
        raise ValueError("Refusing to replace a different result: " + name)
    if not dest.exists():
        dest.write_bytes(contents)
    print(sha256(contents).hexdigest(), name)


text = replace(base, 'if _epoch and not _scratch:', '''_retire = _ckpt_os.getenv("TORCH_NPU_CKPT_RETIRE", "0") == "1"
if _retire and (not _scratch or _epoch):
    raise ValueError("Checkpoint retirement requires SCRATCH=1 and EPOCH=0")
if _epoch and not _scratch:''')

text = replace(text, '''    def nested(self):
        # Retire the outer branch''', '''    def retire(self, frame, x):
        # The original forward is handing a private side allocation to autograd.
        # Retire only our own mode, from its owning thread and outside dispatch.
        b = self.branch
        if (b is None or b.disabled or not b._allocations
                or _ckpt_threading.get_ident() != self.thread
                or getattr(_npu_ckpt_tls, "parent", None) is not frame
                or getattr(frame, "_npu_ckpt_nested", False)
                or _ckpt_mode() is not b or torch._C._len_torch_dispatch_stack() != 1
                or torch._C._dispatch_tls_is_dispatch_key_excluded(torch._C.DispatchKey.Python)
                or not torch._C._dispatch_tls_is_dispatch_key_included(torch._C.DispatchKey.Python)
                or torch.compiler.is_compiling() or torch.jit.is_tracing()
                or torch._C._current_graph_task_id() != -1
                or self.module.current_stream() != self.origin
                or self.module.is_current_stream_capturing()
                or not b.plain(x) or x._is_view()):
            return
        key = _int_key(x)
        owner = b.private.get(key)
        if (owner is None or owner._cdata != x._cdata or not _int_same(owner, x)
                or not any(_int_key(a) == key and
                           b._scratch_identity(a) == b._scratch_identity(x)
                           for a in b._allocations)):
            return
        # Only this mode is on the frame's ExitStack. Pop it before publishing:
        # record_stream must not re-enter the dispatch callback. On failure the
        # original join still runs. Its error path synchronizes the side stream.
        # The frame's normal finally can safely close and join again.
        b.disabled = True
        try:
            self.stack.close()
        finally:
            b.join()
        _int_count("retired")

    def nested(self):
        # Retire the outer branch''')

text = replace(text, '''                if state is not None and state.waiting:
                    state.trigger(frame, x)''', '''                if state is not None and state.waiting:
                    state.trigger(frame, x)
                elif (_retire and state is not None and state.branch is not None
                      and state.branch._allocations):
                    state.retire(frame, x)''')

compile(text, "checkpoint_scratch.py", "exec")
emit("retire.patch", "".join(unified_diff(
    base.splitlines(True), text.splitlines(True),
    "a/overlay/checkpoint_scratch.py", "b/overlay/checkpoint_scratch.py")).encode())
emit("overlay/checkpoint_scratch.py", text.encode())
