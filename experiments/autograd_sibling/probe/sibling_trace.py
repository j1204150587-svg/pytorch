"""Record graph structure and observed gradient metadata without reading device values."""
from collections import deque
import threading
import traceback
from pathlib import Path


def error(stage, exc):
    return [stage, type(exc).__name__,
            [[Path(x.filename).name, x.name, x.lineno] for x in traceback.extract_tb(exc.__traceback__)]]


class Snapshot:
    """One backward. The callbacks close over integer IDs and this object only."""

    def __init__(self, torch, step):
        from torch.multiprocessing.reductions import StorageWeakRef
        self.torch = torch
        self.weak = StorageWeakRef
        self.names = {}
        self.shapes = {}
        self.storage = {}
        self.impls = {}
        self.handles = []
        self.order = []
        self.errors = []
        self.nodes = []
        self.step = step

    def tensor(self, t):
        if t is None:
            return None
        # Weak StorageImpl handles keep identities unique within one backward.
        # They do not retain a TensorImpl or keep its payload alive.
        storage = 0
        impl = 0
        offset = capacity = -1
        stride = ()
        if t.layout == self.torch.strided and not t.is_nested:
            s = t.untyped_storage()
            key = s._cdata
            if key not in self.storage:
                self.storage[key] = (len(self.storage) + 1, self.weak(s))
            storage = self.storage[key][0]
            impl = self.impls.setdefault((storage, t._cdata), len(self.impls) + 1)
            stride = tuple(t.stride())
            offset = t.storage_offset() * t.element_size()
            capacity = s.nbytes()
        desc = (str(t.device), str(t.dtype), str(t.layout), tuple(t.shape), stride,
                t.element_size(), t.is_contiguous(), capacity, t.requires_grad)
        layout = self.shapes.setdefault(desc, len(self.shapes))
        return (storage, impl, layout, offset, None if t.is_inference() else t._version)

    def record(self, index, stage, values, echo=None):
        try:
            slot = self.nodes[index]
            if slot[3 + stage] is not None:
                raise RuntimeError("duplicate event")
            ordinal = len(self.order)
            self.order.append(index if not stage else -1-index)
            token = (threading.get_native_id(), self.torch._C._current_graph_task_id())
            meta = [self.tensor(x) for x in values]
            unchanged = echo is None or [self.tensor(t) for t in echo] == slot[3][3]
            slot[3 + stage] = (ordinal, *token, meta, unchanged)
        except Exception as exc:
            if len(self.errors) < 8:
                self.errors.append(error((stage, index), exc))

    def attach(self, root):
        if root is None or self.nodes:
            raise ValueError("expected one fresh root")
        ids = {root: 0}
        queue = deque([root])
        while queue:
            node = queue.popleft()
            edges = []
            for target, input_nr in node.next_functions:
                if target is not None and target not in ids:
                    ids[target] = len(ids)
                    queue.append(target)
                edges.append((ids.get(target, -1), input_nr))
            name = node.name().split("::")[-1]
            index = ids[node]
            if index != len(self.nodes):
                raise ValueError("node traversal")
            self.nodes.append([self.names.setdefault(name, len(self.names)), node._sequence_nr(),
                               edges, None, None])
        for node, index in ids.items():
            def pre(grad_outputs, i=index):
                self.record(i, 0, grad_outputs)

            def post(grad_inputs, grad_outputs, i=index):
                self.record(i, 1, grad_inputs, grad_outputs)

            self.handles.append(node.register_prehook(pre))
            self.handles.append(node.register_hook(post))
        # ids and queue are local. No retaining reference to a node is kept here.

    def finish(self):
        count = len(self.handles)
        for h in self.handles:
            try:
                h.remove()
            except Exception as exc:
                if len(self.errors) < 8:
                    self.errors.append(error("remove", exc))
        self.handles.clear()
        ns = len(self.storage)
        self.storage.clear()
        self.impls.clear()
        return dict(step=self.step, names=list(self.names), shapes=list(self.shapes), nodes=self.nodes,
                    order=self.order, storage_tokens=ns, removed=count, errors=self.errors)
