"""Independent checkpoint tests shared by CPU simulation and real NPU guard ranks."""
import json
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode as current


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


class ExpectedFailure(ValueError):
    pass


class OtherMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def exercise(c, sample, label):
    """Use real non-reentrant checkpoint and autograd. No training code imported."""
    require(c._npu_ckpt_audit and c._int_enabled and c._reuse_ready and c._npu_ckpt_enable, label)
    demand = c._int_demand
    counts = c._npu_ckpt_counts
    reports = {}
    require(sample.requires_grad and sample.ndim == 1 and sample.numel() % 2 == 0, label)

    def parent():
        return getattr(c._npu_ckpt_tls, "parent", None)

    def clean():
        require(current() is None and parent() is None, (label, current(), parent()))

    def snap():
        return dict(counts)

    def delta(start, name):
        return counts.get(name, 0) - start.get(name, 0)

    def report(name, start):
        stats = {k: delta(start, k) for k in counts if delta(start, k)}
        reports[name] = stats
        print(json.dumps(dict(case=name, label=label, counts=stats), sort_keys=True), flush=True)
        clean()
        return stats

    def check_grad(name, fn, nested=False):
        # Branch-specific checks in fn run only inside the original forward.
        ref = sample.detach().clone().requires_grad_(True)
        control = fn(ref, False)
        control.sum().backward()
        x = sample.detach().clone().requires_grad_(True)
        start = snap()

        def forward(t):
            original = torch._C._current_graph_task_id() == -1
            return fn(t, original)

        value = c.checkpoint(forward, x, use_reentrant=False)
        clean()
        from_forward = snap()
        value.sum().backward()
        torch.testing.assert_close(value, control, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)
        if not nested:
            require(delta(start, "replay") == delta(start, "joined") == 1, (name, dict(counts)))
        # A checkpoint repack must never trigger a new integer branch.
        require(delta(from_forward, "integer_frames") == 0, name)
        return report(name, start)

    def no_integer(t, forward):
        a = t + t
        b = a.square()
        return b + a

    def old_then_fresh(t, forward):
        # No integer was saved yet. The next sort saves an index while its
        # output is being created. Neither index has a tracked producer in E.
        a = t + t
        with torch.no_grad():
            prior = a.argsort()
        if forward and demand:
            require(current() is None, "early mode before first integer pack")
        values, saved = a.sort()
        if forward:
            branch = current()
            require(isinstance(branch, c._IntBranch) and not branch.disabled, "missing mode")
            if demand:
                for v in (prior, saved):
                    k = c._int_key(v)
                    require(k not in branch.produced and k not in branch.private, "retroactive source")
                start = snap()
        left, right = prior // 2, saved // 2
        if forward and demand:
            require(delta(start, "integer_input") == delta(start, "integer_calls") == 0,
                    "an untracked input was moved")
        old = t.index_select(0, left) + t.index_select(0, right)
        if forward:
            start = snap()
        order = t.argsort()
        alias = order.view(2, -1)
        q = order // 2
        y = t.index_select(0, q)
        other = torch.empty_like(order)
        other.copy_(order)
        if forward:
            key = c._int_key(order)
            require(key in branch.protected and key in branch.produced, "unprotected reuse")
            require(delta(start, "integer_input") == 2 and delta(start, "integer_wait") == 1
                    and delta(start, "integer_reuse") == 1, "wrong reuse counters")
            joins = counts["integer_join"]
        alias.zero_()
        if forward:
            require(key not in branch.protected and key not in branch.produced, "write not invalidated")
            require(counts["integer_join"] == joins + 1, "write did not join")
        return old + values + y + t.index_select(0, other)

    def hold_failure(after):
        def fail(t):
            if after:
                t.sort()
                order = t.argsort()
                t.index_select(0, order // 2)
                other = torch.empty_like(order)
                other.copy_(order)
            else:
                t.square()
            raise ExpectedFailure("retained")

        start = snap()
        try:
            c.checkpoint(fail, sample, use_reentrant=False)
        except ExpectedFailure as exc:
            require(exc.args == ("retained",), str(exc))
            held = exc
            clean()
        else:
            raise AssertionError("exception lost")
        require(held.__traceback__ is not None, "missing traceback")
        require(delta(start, "integer_join") == 2 * int(after), "late join")
        require(delta(start, "integer_demand_activated") == int(demand and after), "trigger mismatch")
        require(delta(start, "integer_demand_inactive") == int(demand and not after), "inactive mismatch")
        report("held_after" if after else "held_before", start)
        held.__traceback__ = None

    def nested(t, forward):
        values, _ = t.sort()
        order = t.argsort()
        q = order // 2
        if forward:
            owner, branch = parent(), current()
            require(owner is not None and isinstance(branch, c._IntBranch), "outer state missing")
        # Include a nested exception while an outer side read is pending.
        def fail(inner):
            inner.square()
            raise ExpectedFailure("inner")

        try:
            c.checkpoint(fail, t, use_reentrant=False)
        except ExpectedFailure as exc:
            require(exc.args == ("inner",), str(exc))
            if forward:
                require(parent() is owner and current() is branch, "wrong parent after nested error")
                if demand:
                    require(branch.disabled and not branch.private and not branch.protected,
                            "outer branch not drained")
        else:
            raise AssertionError("nested exception lost")
        inside = c.checkpoint(lambda a: a.square(), t, use_reentrant=False)
        if forward:
            require(parent() is owner and current() is branch, "nested state leaked")
        return values + t.index_select(0, q) + inside

    def nested_first(t, forward):
        y = c.checkpoint(lambda a: a.square(), t, use_reentrant=False)
        values, _ = y.sort()
        if forward and demand:
            require(current() is None, "nested checkpoint allowed late activation")
        return values

    def other_mode(t, forward):
        with OtherMode():
            values, _ = t.sort()
        z, _ = t.sort()
        if forward:
            require(current() is None, "reactivation after conflicting mode")
        return values + z

    clean()
    no = check_grad("no_integer", no_integer)
    require(no.get("integer_demand_inactive", 0) == int(demand), no)
    require((no.get("integer_visits", 0) == 0) == demand, no)
    hold_failure(False)
    hold_failure(True)
    fresh = check_grad("old_then_fresh", old_then_fresh)
    require(fresh.get("integer_demand_activated", 0) == int(demand), fresh)
    require(fresh.get("integer_frames") == fresh.get("integer_reuse") == 1, fresh)
    require(not any(fresh.get("integer_" + k) for k in
                    ("fallback", "rebind_fallback", "unexpected", "demand_fallback")), fresh)
    active = check_grad("nested_active", nested, nested=True)
    pending = check_grad("nested_pending", nested_first, nested=True)
    if demand:
        require(active.get("integer_demand_fallback", 0) > 0, active)
        require(pending.get("integer_demand_fallback", 0) > 0 and not pending.get("integer_frames"), pending)
        guard = check_grad("other_mode", other_mode)
        require(guard.get("integer_demand_fallback", 0) == 1 and not guard.get("integer_frames"), guard)
    clean()
    return reports
