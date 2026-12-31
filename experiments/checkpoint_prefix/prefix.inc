class _PrefixWindow:
    """Issue private, non-gradient temporaries against an earlier origin event.

    Only for audited pure, single-stream eager checkpoint regions. No user
    stream, concurrent mutation, untracked storage access (including reads
    via raw storage, logging or list conversion) or external side effects.
    All origin arguments are held until a join or invalidation. The snapshot
    covers *only* the specific layouts observed before the multi-result call.
    """
    def __init__(self, branch):
        self.b = weakref.proxy(branch)
        self.sources = {}
        self.prefix = None
        self.armed = False
        self.active = False
        self.closed = False
        self.slots = {}
        self.used = set()
        if _npu_ckpt_audit:
            self.ordinal = _npu_ckpt_counts["integer_frames"]
            self.issued = 0

    def reset(self):
        self.sources.clear()
        self.prefix = None
        self.armed = False

    def finish(self):
        b = self.b
        self.reset()
        if not self.active:
            return
        self.active = False
        self.closed = True
        try:
            b.origin.wait_event(b.side.record_event())
            for held, _, _ in self.slots.values():
                held.record_stream(b.origin)
            _int_count("prefix_join")
        except BaseException:
            b.side.synchronize()
            raise
        finally:
            self.slots.clear()
            self.used.clear()

    def plain(self, x):
        return (type(x) is torch.Tensor and x.device == self.b.origin.device
                and x.layout == torch.strided and not x.is_inference()
                and not x.is_conj() and not x.is_neg() and x.is_contiguous()
                and (x.dtype in _int_types or x.is_floating_point())
                and x.numel() > 0)

    def remember(self, x):
        if not self.plain(x):
            return
        k = _int_key(x)
        # Limit retained objects even in a long checkpoint without a fork.
        # Eviction only removes opportunities. Keep the live StorageImpl and
        # original version separately from any alias used by the caller.
        self.sources.pop(k, None)
        if len(self.sources) >= 8:
            self.sources.pop(next(iter(self.sources)))
        self.sources[k] = (x.untyped_storage(), x._version, self.b._scratch_identity(x))

    def matches(self, x, private):
        if not self.plain(x):
            return False
        slot = (self.slots if private else self.sources).get(_int_key(x))
        return (slot is not None and slot[1] == x._version
                and self.b._scratch_identity(x) == slot[2])

    def before(self, func, args, kw, schema, read, keys, regular, alias):
        b = self.b
        if self.closed:
            return False, None
        if (b.private or b.protected or func.namespace != "aten" or len(keys) != len(read)
                or torch.Tag.dynamic_output_shape in func.tags
                or torch.Tag.data_dependent_output in func.tags
                or torch.Tag.nondeterministic_seeded in func.tags):
            self.finish()
            return False, None
        if self.armed and regular and len(keys) == len(set(keys)) and read:
            if (not schema.is_mutable and alias is None and len(read) == 1
                    and b._allocation(schema)
                    and kw.get("layout", torch.strided) in (None, torch.strided)
                    and kw.get("device", b.origin.device) == b.origin.device
                    and not kw.get("pin_memory", False)
                    and kw.get("dtype") in (torch.float16, torch.bfloat16,
                                             torch.float32, torch.float64)
                    and all(a.alias_info is None for a in schema.arguments)
                    and self.matches(read[0], False)
                    and (read[0].dtype in _int_types
                         or any(a.name == "size" and not a.kwarg_only and
                                str(a.type) == "List[int]" for a in schema.arguments))):
                # Keep the same bounded number of retained results and
                # prefix sources. On exhaustion publish before falling back.
                if len(self.slots) >= 8:
                    self.finish()
                    _int_count("prefix_capacity")
                    return False, None
                return True, self.issue(func, args, kw, read, keys, False)
            if (self.active and schema.is_mutable and b._scratch_inplace(schema)
                    and args and args[0] is read[0] and self.matches(read[0], True)
                    and not read[0]._is_view() and read[0].is_floating_point()
                    and any(x.dtype in _int_types for x in read[1:])
                    and all(self.matches(x, True) or self.matches(x, False)
                            for x in read[1:])
                    and not any(x.requires_grad for x in read)):
                return True, self.issue(func, args, kw, read, keys, True)
        if (schema.is_mutable or self.slots.keys() & set(keys)
                or any(a.alias_info and a.alias_info.is_write for a in schema.arguments)):
            self.finish()
        elif (not self.active and len(schema.returns) > 1 and read
              and all(str(t.type) == "Tensor" and t.alias_info is None for t in schema.returns)
              and all(a.alias_info is None for a in schema.arguments)
              and any(s[2][3] in _int_types for s in self.sources.values())
              and any(s[2][3] not in _int_types for s in self.sources.values())):
            self.prefix = b.origin.record_event()
            self.armed = False
            _int_count("prefix_mark")
            return False, self.prefix
        return False, None

    def after(self, marker, out, func, schema, read, keys, regular, alias):
        if self.closed:
            return
        if marker is not None:
            self.armed = (marker is self.prefix and isinstance(out, (tuple, list))
                          and all(self.plain(x) and not x._is_view() and _int_key(x) not in keys
                                  and _int_key(x) not in self.sources for x in out)
                          and any(x.dtype in _int_types for x in out))
            if self.armed:
                _int_count("prefix_armed")
            else:
                self.reset()
        elif (not self.armed and regular and not schema.is_mutable and alias is None
              and len(keys) == len(read)
              and torch.Tag.dynamic_output_shape not in func.tags
              and torch.Tag.data_dependent_output not in func.tags
              and all(a.alias_info is None for a in schema.arguments)):
            for x in read:
                if x.dtype in _int_types:
                    self.remember(x)
            if (type(out) is torch.Tensor and out.is_floating_point() and not out._is_view()
                    and out.layout == torch.strided and _int_key(out) not in keys):
                self.remember(out)

    def issue(self, func, args, kw, read, keys, writing):
        b = self.b
        try:
            if not self.active:
                b.side.wait_event(self.prefix)
                self.active = True
                _int_count("prefix_wait")
            for x, k in zip(read, keys):
                if k not in self.slots and k not in self.used:
                    x.record_stream(b.side)
                    self.used.add(k)
                    _int_count("prefix_input")
            with b.mod.stream(b.side):
                result = func(*args, **kw)
            _int_count("prefix_write" if writing else "prefix_factory")
            if _npu_ckpt_audit:
                _int_count("prefix_op_" + str(func))
                # Audit only. Distinguish partial first-step dispatch from
                # steady frame coverage without using it for eligibility.
                if self.ordinal < 256:
                    bit = 1 << self.ordinal
                    if writing:
                        _npu_ckpt_counts["prefix_write_mask"] |= bit
                    else:
                        self.issued += 1
                        if self.issued <= 2:
                            _npu_ckpt_counts["prefix_factory%d_mask" % self.issued] |= bit
            valid = (self.plain(result) and result.is_floating_point()
                     and not result.requires_grad and not result._is_view()
                     and not result.storage_offset())
            if writing:
                self.armed = False
                valid = (valid and self.b._scratch_identity(result) == self.slots[keys[0]][2]
                         and _int_same(result, read[0]))
            elif valid:
                key = _int_key(result)
                valid = (key not in self.sources and key not in self.slots
                         and key not in self.b.produced and key not in keys)
                if valid:
                    self.slots[key] = (result.detach(), result._version, b._scratch_identity(result))
            if not valid:
                b.disabled = True
                b.side.synchronize()
                if type(result) is torch.Tensor and result.device == b.origin.device:
                    result.record_stream(b.origin)
                self.finish()
                _int_count("prefix_unexpected")
            return result
        except BaseException:
            b.disabled = True
            b.side.synchronize()
            self.finish()
            raise
