"""Worker-only diagnostic wrapper. The installed checkpoint module stays untouched."""
import ctypes as _ep_ct
import os as _ep_os
from pathlib import Path as _EpPath

_ep_rank = int(_ep_os.environ["LOCAL_RANK"])
_ep_lib = _ep_ct.PyDLL(None)  # Preserve the GIL across the tiny clock calls.
_ep_enter = _ep_lib.q67_enter
_ep_enter.argtypes = [_ep_ct.c_void_p, _ep_ct.c_int, _ep_ct.c_int]
_ep_enter.restype = _ep_ct.c_int
_ep_leave = _ep_lib.q67_leave
_ep_leave.argtypes = [_ep_ct.c_int]
_ep_leave.restype = None


def _ep_sync(old):
    if _ep_enter(old.npu_event, _ep_rank, _npu_ckpt_tls._ep_mark):
        raise RuntimeError("missing or nested event handle")
    failed = 1
    try:
        old.synchronize()
        failed = 0
    finally:
        _ep_leave(failed)


_ep_source = _EpPath(_ep_os.environ["Q67_PROBE_ORIGINAL"])
_ep_text = _ep_source.read_text(encoding="utf8")
_ep_marker = "def _npu_ckpt_mark(origin):"
_ep_wait = "            old.synchronize()"
if _ep_text.count(_ep_marker) != 1 or _ep_text.count(_ep_wait) != 1:
    raise RuntimeError("unexpected checkpoint pacing source")
_ep_text = _ep_text.replace(_ep_marker, _ep_marker +
                            "\n    _npu_ckpt_tls._ep_mark = getattr(_npu_ckpt_tls, '_ep_mark', 0) + 1")
_ep_text = _ep_text.replace(_ep_wait, "            _ep_sync(old)")
exec(compile(_ep_text, str(_ep_source), "exec", dont_inherit=True), globals())
