"""Generate a PyTorch 2.10 checkpoint module with optional inter-frame pacing."""
import argparse
import hashlib
from pathlib import Path

from patch_bounded import patch as bounded

BOUND_HASH = "610cec2bcb9c7d674e21db15923fff722180671c73a3d0feea9893a2479e26f9"
PROGRESS = '''
def _ckpt_progress_config():
    option = _ckpt_os.getenv("TORCH_NPU_CKPT_PROGRESS", "0")
    if option in ("0", "") or not (_npu_ckpt_enable and _npu_ckpt_bound):
        return None
    values = tuple(map(int, option.split(",")))
    if len(values) != 2 or not all(0 < v < 100 for v in values):
        raise ValueError("checkpoint progress expects unpack,pack in percent")
    return values


_npu_ckpt_progress = _ckpt_progress_config()


class _NpuReplayPacing:
    """A soft dependency on already issued work. Never carries tensors."""

    def __init__(self, ticket, side, total):
        unpack, pack = _npu_ckpt_progress
        self.remaining = (unpack * total + 99) // 100
        self.fence = (pack * total + 99) // 100
        self.side = side
        self.previous = None
        # Limit the handoff to the immediate predecessor in this thread.
        progress = getattr(_npu_ckpt_tls, "progress", None)
        _npu_ckpt_tls.progress = None
        if progress and progress[:2] == (ticket.gid, ticket.origin):
            self.previous = progress[2]

    def consumed(self, ticket, stream):
        self.remaining -= 1
        if (self.remaining == 0 and stream == ticket.origin
                and ticket.gid == torch._C._current_graph_task_id()):
            _npu_ckpt_tls.progress = (ticket.gid, stream, stream.record_event())
            if _npu_ckpt_audit:
                _npu_ckpt_counts["progress_record"] += 1

    def on_pack(self, ticket, count):
        if self.previous is not None and count == self.fence:
            event, self.previous = self.previous, None
            if (ticket.gid == torch._C._current_graph_task_id()
                    and ticket.module.current_stream() == self.side):
                self.side.wait_event(event)
                if _npu_ckpt_audit:
                    _npu_ckpt_counts["progress_wait"] += 1


'''


def patch(source):
    raw = bounded(source)
    if hashlib.sha256(raw).hexdigest() != BOUND_HASH:
        raise ValueError("unexpected bounded checkpoint source")
    code = raw.decode()
    def replace(before, after):
        nonlocal code
        if code.count(before) != 1:
            raise ValueError("unexpected checkpoint anchor: " + before)
        code = code.replace(before, after)

    marker = "class _NpuCheckpointTicket:"
    replace(marker, PROGRESS.lstrip() + marker)
    marker = "        self.ready = origin.record_event()"
    replace(marker, marker + "\n        self.pacing = None")
    marker = "        tensor.record_stream(stream)"
    replace(marker, marker + """
        if self.pacing is not None:
            self.pacing.consumed(self, stream)""")
    marker = "        side.wait_event(ticket.ready)"
    replace(marker, """        if _npu_ckpt_progress is not None:
            ticket.pacing = _NpuReplayPacing(ticket, side, len(frame.weak_holders))
""" + marker)
    marker = "            target_frame.recomp_counter[gid] += 1"
    replace(marker, marker + """
            if _npu_ckpt_progress is not None:
                ticket = getattr(target_frame, "_npu_ckpt_ticket", None)
                if ticket is not None and ticket.gid == gid and ticket.pacing is not None:
                    ticket.pacing.on_pack(ticket, recomp_idx + 1)""")
    compile(code, "torch/utils/checkpoint.py", "exec")
    return code.encode()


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
