"""Guard cases shared by the real two-rank run and CPU event simulation."""
from contextlib import nullcontext

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode as current


def require(ok, what):
    if not ok:
        raise AssertionError(what)


def clean(c):
    require(current() is None and getattr(c._npu_ckpt_tls, "parent", None) is None,
            "checkpoint leaked a mode or parent")


def delta(c, before):
    return {k: v - before.get(k, 0) for k, v in c._npu_ckpt_counts.items()
            if v != before.get(k, 0)}


class Other(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def inverse(order):
    idx = torch.empty_like(order)
    idx.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    return idx


def task(x, case, c=None):
    # The first sort saves an integer for backward. The next two orders
    # occupy distinct storage. A write using only flat must stay on origin.
    warm = x.sort().values
    flat = (-x).argsort()
    order = x.argsort()
    out = warm.new_zeros(x.numel(), dtype=torch.float32)
    out.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
    grouped = warm.index_select(0, order // 2)
    alias = order.view(-1) if case in ("invalid_before", "alias_write") else None
    if case == "invalid_before":
        # Change the version without changing the permutation.
        alias.add_(0)
    idx = inverse(order)
    if case == "abort":
        raise ArithmeticError("before publication")
    if case == "alias_write":
        # A conflicting write via an alias must close the side read. No
        # stale source may enable another side copy until a new proof.
        b = current()
        if b is not None:
            require(isinstance(b, c._IntBranch), "unexpected mode")
            key = c._int_key(order)
            require(key in b.produced and key in b.protected and b.private,
                    "missing side read")
        alias.zero_()
        if b is not None:
            require(key not in b.produced and not b.protected and not b.private
                    and not b._allocations, "stale source or private ownership")
        extra = torch.empty_like(order)
        extra.copy_(order)
        grouped = grouped + warm.index_select(0, extra)
    if case == "view":
        idx = idx.view(-1)
    if case == "metadata":
        idx.unsqueeze_(0).squeeze_(0)
    if case == "nested":
        term = c.checkpoint(lambda t: t * t, x, use_reentrant=False) if c else x * x
        grouped = grouped + term
    gathered = x.index_select(0, idx)
    if case == "post_abort":
        raise ArithmeticError("after publication")
    if case == "late":
        # Handing the first result to autograd should end the side policy.
        if c and getattr(c._npu_ckpt_tls, "parent", None) is not None:
            require(current() is None, "mode still active after publication")
        gathered = gathered + x.index_select(0, inverse((-x).argsort()))
    return warm + out + grouped + gathered


def verify(cnt, arm, case):
    active = arm == "p" and case not in ("nondefault", "outer_mode")
    # invalid_before keeps only the independent factory arange eligible.
    full = active and case != "invalid_before"
    retired = active and case in ("regular", "late", "post_abort", "recovered")
    expected = dict(frames=int(active), demand_activated=int(active),
                    scratch_wait=0, scratch_write=0, scratch_fresh=0, unexpected=0,
                    join=int(active), wait=int(full), input=int(full),
                    calls=3 if full else int(active), retired=int(retired),
                    rebind_fallback=int(active and case == "metadata"),
                    epoch_advance=0, epoch_covered=0)
    for key, n in expected.items():
        require(cnt.get("integer_" + key, 0) == n, (case, arm, key, n, cnt))
    actual = {k: n for k, n in cnt.items() if k.startswith("integer_op_")}
    wanted = {}
    if active:
        wanted["integer_op_aten.arange.default"] = 1
    if full:
        wanted["integer_op_aten.empty_like.default"] = 1
        wanted["integer_op_aten.scatter_.src"] = 1
    require(actual == wanted, (case, actual, wanted))
    if case in ("nondefault", "outer_mode"):
        require(cnt.get("integer_demand_fallback", 0) >= int(arm == "p"), cnt)
    if case not in ("nested", "nondefault", "outer_mode", "abort", "post_abort"):
        for key in ("ready", "replay", "joined"):
            require(cnt.get(key, 0) == 1, (case, key, cnt))


def exercise(c, dev, arm, module):
    require(arm in ("b", "p") and c._int_enabled == c._int_demand == c._private_only == (arm == "p"), arm)
    require(c._npu_ckpt_enable and c._npu_ckpt_bound and c._npu_ckpt_audit and
            c._npu_ckpt_progress is None and not (c._epoch or c._reuse_ready or c._scratch),
            "wrong policy")
    sample = torch.arange(256, 0, -1, dtype=torch.float32).to(dev)
    held = []
    for case in ("regular", "late", "view", "invalid_before", "alias_write", "metadata",
                 "nested", "outer_mode", "nondefault", "abort", "post_abort", "recovered"):
        clean(c)
        ref = sample.detach().clone().requires_grad_(True)
        x = sample.detach().clone().requires_grad_(True)
        if case not in ("abort", "post_abort"):
            expected = task(ref, case)
            expected.sum().backward()
        scope = nullcontext()
        if case == "outer_mode":
            scope = Other()
        if case == "nondefault":
            module.synchronize()
            scope = module.stream(module.Stream(device=dev))
        before = dict(c._npu_ckpt_counts)
        with scope:
            try:
                value = c.checkpoint(lambda t: task(t, case, c), x, use_reentrant=False)
            except ArithmeticError as exc:
                require((case, str(exc)) in (("abort", "before publication"),
                                             ("post_abort", "after publication")), exc)
                held.append(exc)
                clean(c)
            else:
                require(case not in ("abort", "post_abort"), case)
                value.sum().backward()
                if case == "outer_mode":
                    require(current() is scope, "foreign mode popped")
        clean(c)
        if case == "nondefault":
            module.synchronize()
        if case not in ("abort", "post_abort"):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
            torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)
        cnt = delta(c, before)
        print("PRIVATE_CASE", arm, case, cnt, flush=True)
        verify(cnt, arm, case)
    require(len(held) == 2, "missing retained exceptions")
    module.synchronize()
    print("PRIVATE_CASES_OK", arm, flush=True)
