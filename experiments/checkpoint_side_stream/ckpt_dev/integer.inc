# Only for audited single-stream pure checkpoints. No third-party dispatch
# modes, concurrent mutation, stream switches or access via raw pointers.
from torch.utils._python_dispatch import TorchDispatchMode as _IntMode
_int_enabled = _ckpt_os.getenv("TORCH_NPU_CKPT_INTEGRAL", "0") == "1"
_int_types = {torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool}


def _int_count(key):
    if _npu_ckpt_audit:
        _npu_ckpt_counts["integer_" + key] += 1


def _int_key(x):
    return x.untyped_storage()._cdata


def _int_same(storage_tensor, arg):
    # A factory can rewrap the tensor before it reaches __torch_dispatch__.
    # Retain and compare StorageImpl, never the Python object identity.
    return (storage_tensor is not None and _int_key(storage_tensor)==_int_key(arg)
            and arg.dtype==storage_tensor.dtype and arg.size()==storage_tensor.size()
            and arg.stride()==storage_tensor.stride()
            and arg.storage_offset()==storage_tensor.storage_offset()
            and arg._version==storage_tensor._version)


class _IntBranch(_IntMode):
    def __init__(self, origin, module):
        super().__init__()
        self.origin, self.mod = origin, module
        if not hasattr(_npu_ckpt_tls, "integral"):
            _npu_ckpt_tls.integral = {}
        pool = _npu_ckpt_tls.integral
        if origin.device not in pool:
            pool[origin.device] = module.Stream(device=origin.device)
        self.side = pool[origin.device]
        self.disabled = self.side == origin
        self.produced = {}  # StorageImpl -> retained tensor, version, ready event
        self.private = {}   # only allocations on side, before publication
        self.protected = set()
        _int_count("frames")

    def join(self):
        if self.private or self.protected:
            try:
                self.origin.wait_event(self.side.record_event())
                for x in self.private.values():
                    x.record_stream(self.origin)
                _int_count("join")
            except BaseException:
                self.side.synchronize()
                raise
            finally:
                self.private.clear()
                self.protected.clear()

    def plain(self, x):
        return (type(x) is torch.Tensor and x.device == self.origin.device
                and not x.requires_grad and x.layout == torch.strided
                and x.dtype in _int_types and not x.is_inference())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if self.disabled:
            return func(*args, **kw)
        if (self.mod.current_stream() != self.origin
                or not hasattr(func, "_schema") or self.mod.is_current_stream_capturing()):
            self.join()
            self.side.synchronize()
            self.disabled = True
            _int_count("fallback")
            return func(*args, **kw)
        schema = func._schema
        read = [x for x in _ckpt_leaves((args, kw)) if isinstance(x, torch.Tensor)]
        regular = (func.namespace == "aten" and len(schema.returns) == 1
                   and str(schema.returns[0].type) == "Tensor"
                   and torch.Tag.nondeterministic_seeded not in func.tags)
        alias = schema.returns[0].alias_info if regular else None
        mutable = schema.is_mutable
        move = (regular and (alias is None or alias.is_write) and
                all(self.plain(x) for x in read) and
                kw.get("dtype") in (_int_types | {None}) and
                kw.get("device", self.origin.device) == self.origin.device and
                (read or ("device" in kw and all(type(v) is int for v in args)
                          and kw.get("dtype", torch.int64) in _int_types)))
        keys = [_int_key(x) for x in read if type(x) is torch.Tensor and x.layout == torch.strided
                and x.device == self.origin.device]
        if move:
            move = all(k in self.private or (k in self.produced
                         and x._version == self.produced[k][1]) for x, k in zip(read, keys))
        if (regular and alias is not None and not mutable and len(read)==1
                and self.plain(read[0]) and keys[0] in self.private):
            # Only carry private ownership through same-layout storage aliases.
            # Even if this schema materializes a copy, it executes on the owner.
            try:
                with self.mod.stream(self.side):
                    v = func(*args, **kw)
            except BaseException:
                self.side.synchronize()
                raise
            src = read[0]
            if (self.plain(v) and _int_key(v)==keys[0] and v.dtype==src.dtype
                    and v.size()==src.size() and v.stride()==src.stride()
                    and v.storage_offset()==src.storage_offset()):
                self.private[keys[0]] = v
                _int_count("alias")
            else:
                self.join()
                if type(v) is torch.Tensor and v.device==self.origin.device:
                    v.record_stream(self.origin)
            return v
        if move and mutable:
            writes = [args[i] if i < len(args) else kw.get(a.name)
                      for i, a in enumerate(schema.arguments) if a.alias_info and a.alias_info.is_write]
            move = (len(writes) == 1 and type(writes[0]) is torch.Tensor
                    and _int_same(self.private.get(_int_key(writes[0])),writes[0]))
        if not move:
            opaque = func.namespace != "aten" or len(keys) != len(read)
            if opaque or self.private.keys() & set(keys) or (mutable and self.protected.intersection(keys)):
                self.join()
            if mutable:
                for k in keys:
                    self.produced.pop(k, None)
            out = func(*args, **kw)
            if not mutable and func.namespace == "aten":
                for x in (out if isinstance(out, (tuple, list)) else (out,)):
                    if (self.plain(x) and not x._is_view() and _int_key(x) not in keys
                            and _int_key(x) not in self.produced and _int_key(x) not in self.private):
                        self.produced[_int_key(x)] = (x, x._version, self.origin.record_event())
                        _int_count("ready")
            return out
        for x, k in zip(read, keys):
            if k not in self.private and k not in self.protected:
                self.side.wait_event(self.produced[k][2])
                x.record_stream(self.side)
                self.protected.add(k)
                _int_count("input")
        try:
            with self.mod.stream(self.side):
                out = func(*args, **kw)
        except BaseException:
            self.side.synchronize()
            raise
        _int_count("calls")
        if _npu_ckpt_audit:
            _int_count("op_" + str(func))
        if (not self.plain(out) or out._is_view()
                or (mutable and not _int_same(out,writes[0]))
                or (not mutable and (_int_key(out) in self.private or _int_key(out) in self.produced))):
            self.side.synchronize()
            if type(out) is torch.Tensor and out.device == self.origin.device:
                out.record_stream(self.origin)
            self.join()
            _int_count("unexpected")
            return out
        self.private[_int_key(out)] = out
        return out


@contextlib.contextmanager
def _int_scope(module, origin, versions):
    if not _int_enabled or versions is None:
        yield
        return
    branch = _IntBranch(origin, module)
    try:
        with branch:
            yield
    finally:
        branch.join()
