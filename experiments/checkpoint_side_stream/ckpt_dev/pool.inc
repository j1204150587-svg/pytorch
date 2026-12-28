# For opt-in, single-worker, serial eager backward using the native NPU
# caching allocator. Keep record_stream as the default lifetime protection.
import sys as _ckpt_pool_sys

_npu_ckpt_pool = _ckpt_os.getenv("TORCH_NPU_CKPT_SIDE_POOL", "0") == "1"


def _npu_ckpt_erase_api():
    utils = _ckpt_pool_sys.modules.get("torch_npu.npu.utils")
    return getattr(utils, "_erase_stream", None)


class _NpuCheckpointPool:
    def __init__(self, ticket, side, erase):
        self.gid = ticket.gid
        self.module = ticket.module
        self.origin = ticket.origin
        self.side = side
        self.erase = erase
        self.pending = {}
        self.closed = False

    def close(self):
        # The final batch has no following replay. Drop our references
        # with every allocator stream tag intact, even on another thread.
        self.closed = True
        if _npu_ckpt_audit:
            _npu_ckpt_counts["pool_tail"] += len(self.pending)
        self.pending.clear()

    def retire(self, mark):
        pending, self.pending = self.pending, {}
        if (self.closed or self.gid != torch._C._current_graph_task_id()
                or self.module.current_stream() != self.origin
                or self.module.is_current_stream_capturing()):
            if _npu_ckpt_audit:
                _npu_ckpt_counts["pool_guard"] += len(pending)
            return
        # The reverse wait is ordered after side.done, and mark precedes
        # the current origin.wait_event(done). No host synchronize here.
        with self.module.stream(self.side):
            self.side.wait_event(mark)
            if _npu_ckpt_audit:
                _npu_ckpt_counts["pool_wait"] += 1
            if self.module.current_stream() != self.side:
                if _npu_ckpt_audit:
                    _npu_ckpt_counts["pool_guard"] += len(pending)
                return
            for key in pending:
                t = pending[key]
                # Exactly one tensor in this dictionary. The other two
                # Python references are the local t and getrefcount's arg.
                # _storage_Use_Count takes a StorageImpl address. Check
                # identity again while t pins that exact storage.
                if (_ckpt_pool_sys.getrefcount(t) != 3 or t._use_count() != 1
                        or torch._C._storage_address(t) != key
                        or torch._C._storage_Use_Count(key) != 1):
                    if _npu_ckpt_audit:
                        _npu_ckpt_counts["pool_shared"] += 1
                    continue
                # Native eraseStream checks that the active stream is the
                # allocation stream. Its Python binding has no return value.
                self.erase(t, self.origin)
                if _npu_ckpt_audit:
                    _npu_ckpt_counts["pool_erase_call"] += 1
                    _npu_ckpt_counts["pool_logical_bytes"] += t.numel() * t.element_size()
        pending.clear()


def _npu_ckpt_open_pool(ticket, side, tensors):
    ref = getattr(_npu_ckpt_tls, "pool_ref", None)
    pool = ref() if ref is not None else None
    if pool is None or pool.closed or pool.gid != ticket.gid:
        erase = _npu_ckpt_erase_api()
        if (not callable(erase) or _ckpt_pool_sys.implementation.name != "cpython"
                or not hasattr(torch._C, "_storage_address")
                or not hasattr(torch._C, "_storage_Use_Count")
                or not hasattr(torch.Tensor, "_use_count")):
            if _npu_ckpt_audit:
                _npu_ckpt_counts["pool_unavailable"] += 1
            return None
        pool = _NpuCheckpointPool(ticket, side, erase)
        # Only the current GraphTask owns the bucket between replays.
        # TLS and tickets hold weak references. A failed GraphTask can
        # discard its callbacks without pinning saved tensors in TLS.
        torch.autograd.Variable._execution_engine.queue_callback(pool.close)
        ref = _npu_ckpt_tls.pool_ref = weakref.ref(pool)
        if _npu_ckpt_audit:
            _npu_ckpt_counts["pool_open"] += 1
    elif (pool.module is not ticket.module or pool.origin != ticket.origin
          or pool.side != side):
        if _npu_ckpt_audit:
            _npu_ckpt_counts["pool_mismatch"] += 1
        return None
    ticket.pool_ref = ref
    ticket.input_storages = frozenset(torch._C._storage_address(x) for x in tensors)
    return pool


def _npu_ckpt_stash(ticket, tensor):
    ref = getattr(ticket, "pool_ref", None)
    pool = ref() if ref is not None else None
    if (pool is None or pool.closed or ref is not getattr(_npu_ckpt_tls, "pool_ref", None)
            or pool.gid != torch._C._current_graph_task_id()
            or getattr(_npu_ckpt_tls, "active", False)
            or type(tensor) is not torch.Tensor or tensor.requires_grad
            or tensor.is_inference() or not tensor.numel()):
        if _npu_ckpt_audit:
            _npu_ckpt_counts["pool_skip"] += 1
        return
    key = torch._C._storage_address(tensor)
    if key in ticket.input_storages:
        if _npu_ckpt_audit:
            _npu_ckpt_counts["pool_input"] += 1
        return
    if key not in pool.pending:
        pool.pending[key] = tensor
        if _npu_ckpt_audit:
            _npu_ckpt_counts["pool_stash"] += 1
    elif _npu_ckpt_audit:
        _npu_ckpt_counts["pool_duplicate"] += 1
