"""Create a separate checkpoint.py from the pinned PyTorch 2.10 source."""
import argparse
import hashlib
from pathlib import Path


BASE_SHA = "b6ac0745d58fc891f0f741b433e4fdd59efb1e9fe991c6b3f2b8fc460f7d5d7a"


def patch(source):
    if hashlib.sha256(source).hexdigest() != BASE_SHA:
        raise ValueError("unexpected upstream checkpoint.py, inspect the version before patching")
    code = source.decode("utf8")

    def replace(before, after):
        nonlocal code
        if code.count(before) != 1:
            raise ValueError("unexpected patch anchor: " + before)
        code = code.replace(before, after)

    marker = "class _checkpoint_hook(torch.autograd.graph.saved_tensors_hooks):"
    helper = Path(__file__).with_name("side_stream.inc").read_text(encoding="utf8")
    replace(marker, helper.rstrip() + "\n\n\n" + marker)
    before = """    with _checkpoint_hook(new_frame), forward_context:
        yield
    new_frame.forward_completed = True"""
    replace(before, """    if _npu_ckpt_enable and device_type == "npu":
        with _npu_ckpt_frame(new_frame, fn, args, kwargs, context_fn,
                             preserve_rng_state, device_module):
            with _checkpoint_hook(new_frame), forward_context:
                yield
    else:
        with _checkpoint_hook(new_frame), forward_context:
            yield
    new_frame.forward_completed = True""")
    before = """                try:
                    with _recomputation_hook(
                        weakref.ref(frame), gid
                    ), torch.autograd.enable_grad():
                        # See Note: [compiled autograd and checkpoint unpack hook]
                        _run_fn_with_dynamo_disabled(frame.recompute_fn, *args)
                except _StopRecomputationError:
                    pass"""
    replace(before, """                if _npu_ckpt_enable or _npu_ckpt_audit:
                    with _npu_ckpt_replay(frame, gid, args):
                        try:
                            with _recomputation_hook(
                                weakref.ref(frame), gid
                            ), torch.autograd.enable_grad():
                                _run_fn_with_dynamo_disabled(frame.recompute_fn, *args)
                        except _StopRecomputationError:
                            pass
                else:
""" + "\n".join("    " + line for line in before.splitlines()))
    marker = """            ret = frame.recomputed[gid][holder.handles[gid]]
            holder.handles[gid] = None"""
    replace(marker, """            ret = frame.recomputed[gid][holder.handles[gid]]
            if _npu_ckpt_enable:
                ticket = getattr(frame, "_npu_ckpt_ticket", None)
                if ticket is not None and ticket.gid == gid:
                    ticket.consume(ret)
            holder.handles[gid] = None""")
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
