"""Rebuild an isolated PyTorch 2.10 checkpoint overlay from the measured D+R source."""
from pathlib import Path
import argparse
import difflib
import hashlib

SRC='48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd'
ROOT=Path(__file__).resolve().parent
body='''
# This only adds ordering between operations already enqueued on this worker.
# Never keep a reference to a Node, a ticket, or an autograd graph in TLS.
_npu_ckpt_first_node = (
    _ckpt_os.getenv("TORCH_NPU_CKPT_FIRST_NODE", "0") == "1"
    and _npu_ckpt_enable and _npu_ckpt_bound and _npu_ckpt_progress is None
    and hasattr(torch._C, "_current_autograd_node")
)


class _NpuFirstNode:
    def __init__(self, ticket, side, previous):
        self.first = None
        self.closed = False
        self.key = object()
        _npu_ckpt_tls.first_node = (ticket.gid, ticket.origin, self.key, None)
        if previous is not None and previous[:2] == (ticket.gid, ticket.origin):
            event = previous[3]
            if event is not None:
                side.wait_event(event)
                if _npu_ckpt_audit:
                    _npu_ckpt_counts["node_wait"] += 1

    def consumed(self, ticket, stream):
        if self.closed:
            return
        current = getattr(_npu_ckpt_tls, "first_node", None)
        if (current is None or current[2] is not self.key or stream != ticket.origin
                or ticket.gid != torch._C._current_graph_task_id()
                or ticket.module.is_current_stream_capturing()):
            self.closed = True
            return
        # A changed sequence number means we have left the previous consumer.
        # Non-unique numbers can only defer or suppress this optional fence.
        node = torch._C._current_autograd_node()
        if node is None or not hasattr(node, "_sequence_nr"):
            self.closed = True
            return
        seq = node._sequence_nr()
        if self.first is None:
            self.first = seq
        elif seq != self.first:
            self.closed = True
            _npu_ckpt_tls.first_node = (*current[:3], stream.record_event())
            if _npu_ckpt_audit:
                _npu_ckpt_counts["node_record"] += 1

'''

def build(raw):
    assert hashlib.sha256(raw).hexdigest()==SRC
    original=raw.decode()
    def sub(text,target,value):
        assert text.count(target)==1
        return text.replace(target,value)
    src=sub(original,'class _NpuReplayPacing:',body+'\nclass _NpuReplayPacing:')
    mark='def _npu_ckpt_replay(frame, gid, args):\n'
    src=sub(src,mark,mark+'''    if _npu_ckpt_first_node:
        previous = getattr(_npu_ckpt_tls, "first_node", None)
        _npu_ckpt_tls.first_node = None
''')
    mark='        side.wait_event(ticket.ready)\n'
    src=sub(src,mark,mark+'''        if _npu_ckpt_first_node:
            ticket.pacing = _NpuFirstNode(ticket, side, previous)
''')
    compile(src,'checkpoint_scratch.py','exec')
    patch=''.join(difflib.unified_diff(original.splitlines(True),src.splitlines(True),
        'a/torch/utils/checkpoint.py','b/torch/utils/checkpoint.py'))
    return {'firstnode.patch':patch.encode(),'overlay/checkpoint_scratch.py':src.encode()}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,nargs='?',default=ROOT.parent/'Qwen3-MoE-Infra67-registration/measured/overlay/checkpoint_progress.py')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    for n,raw in build(args.source.read_bytes()).items():
        path=ROOT/n
        if args.check:
            assert path.read_bytes()==raw
        else:
            path.parent.mkdir(exist_ok=True)
            with path.open('xb') as f:f.write(raw)
        print(hashlib.sha256(raw).hexdigest(),n)
