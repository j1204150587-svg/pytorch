"""Generate a separate event-ordered checkpoint storage reuse experiment."""
import argparse
import hashlib
from pathlib import Path

from patch_checkpoint import patch as patch_v1


V1_SHA = "7755a8451116535258bfacd748376a8c9e7fe4bfd80657670ff2a6c0e4b3e011"


def patch(source):
    v1 = patch_v1(source)
    if hashlib.sha256(v1).hexdigest() != V1_SHA:
        raise ValueError("unexpected v1 output")
    code = v1.decode("utf8")

    def replace(before, after):
        nonlocal code
        if code.count(before) != 1:
            raise ValueError("unexpected v1 anchor: " + before)
        code = code.replace(before, after)

    marker = "class _NpuCheckpointTicket:"
    helper = Path(__file__).with_name("pool.inc").read_text(encoding="utf8")
    replace(marker, helper.rstrip() + "\n\n\n" + marker)
    replace("""        tensor.record_stream(stream)
        if _npu_ckpt_audit:""", """        tensor.record_stream(stream)
        if _npu_ckpt_pool and stream == self.origin:
            _npu_ckpt_stash(self, tensor)
        if _npu_ckpt_audit:""")
    replace("""        side.wait_event(ticket.ready)""", """        pool = _npu_ckpt_open_pool(ticket, side, tensors) if _npu_ckpt_pool else None
        side.wait_event(ticket.ready)""")
    replace("""                ticket.done = side.record_event()
                origin.wait_event(ticket.done)""", """                ticket.done = side.record_event()
                # Record a progress event after earlier main-stream consumers,
                # before main waits on the current replay's completion.
                mark = origin.record_event() if pool is not None and pool.pending else None
                origin.wait_event(ticket.done)""")
    replace("""                _npu_ckpt_counts["joined"] += 1
    finally:""", """                _npu_ckpt_counts["joined"] += 1
        # Only on success. The side-stream wait follows done, so this does
        # not serialize the current replay behind the previous consumer.
        if mark is not None:
            pool.retire(mark)
    finally:""")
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
