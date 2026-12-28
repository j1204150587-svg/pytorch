"""Build an opt-in two-frame pacing variant from a verified v1 patch."""
import argparse
import hashlib
from pathlib import Path

from patch_checkpoint import patch as patch_v1


V1_SHA = "7755a8451116535258bfacd748376a8c9e7fe4bfd80657670ff2a6c0e4b3e011"
HELPER = '''
_npu_ckpt_bound = _ckpt_os.getenv("TORCH_NPU_CKPT_SIDE_BOUND", "0") == "2"


def _npu_ckpt_mark(origin):
    # One default stream per device, scoped to the autograd worker.
    # Keep pacing across graph tasks without holding any graph or tensor.
    marks = getattr(_npu_ckpt_tls, "marks", None)
    if marks is None:
        marks = _npu_ckpt_tls.marks = {}
    previous = marks.get(origin.device)
    if previous is not None and previous[0] == origin:
        old = previous[1]
        if old.query():
            if _npu_ckpt_audit:
                _npu_ckpt_counts["bound_ready"] += 1
        else:
            old.synchronize()
            if _npu_ckpt_audit:
                _npu_ckpt_counts["bound_wait"] += 1
    # This is the start of frame k, after consumption of frame k-1 in
    # a sequential graph. Only frame k+1 may wait on this marker.
    marks[origin.device] = (origin, origin.record_event())
    if _npu_ckpt_audit:
        _npu_ckpt_counts["bound_mark"] += 1


'''


def patch(source):
    v1 = patch_v1(source)
    if hashlib.sha256(v1).hexdigest() != V1_SHA:
        raise ValueError("unexpected v1 output, inspect changes before applying pacing")
    code = v1.decode("utf8")
    helper_marker = "def _npu_ckpt_inputs(fn, inputs):"
    wait_marker = "        side.wait_event(ticket.ready)"
    if code.count(helper_marker) != 1 or code.count(wait_marker) != 1:
        raise ValueError("unexpected v1 anchors")
    code = code.replace(helper_marker, HELPER.lstrip() + helper_marker)
    code = code.replace(wait_marker, """        if _npu_ckpt_bound:
            _npu_ckpt_mark(origin)
""" + wait_marker)
    compile(code, "torch/utils/checkpoint.py", "exec")
    return code.encode("utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    content = patch(args.source.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(content)
    print(hashlib.sha256(content).hexdigest(), args.output)
