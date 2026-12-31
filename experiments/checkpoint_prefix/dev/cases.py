"""One set of eager checkpoint guard tests for CPU simulation and both NPU workers."""
from contextlib import nullcontext

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode as current


ARMS = {("0", "0"): "b", ("1", "0"): "p", ("0", "1"): "f", ("1", "1"): "j"}
ABORTS = {"abort_factory", "abort_write"}
FALLBACK = {"nondefault", "outer_mode"}
CASES = (
    "regular", "invalid_int", "invalid_float", "changed_span", "late_source",
    "protected_alias", "target_alias", "out_target", "metadata", "nondefault",
    "outer_mode", "abort_factory", "abort_write", "recovered",
)


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def clean(c):
    require(current() is None and getattr(c._npu_ckpt_tls, "parent", None) is None,
            "checkpoint leaked a dispatch mode or parent")


def delta(c, before):
    return {k: v - before.get(k, 0) for k, v in c._npu_ckpt_counts.items()
            if v != before.get(k, 0)}


class Other(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


def task(x, ids, case, c=None):
    # Trigger the original checkpoint pack hook before creating either source.
    warm = x.sort().values
    scores = warm.to(torch.bfloat16)
    owned = ids.clone()
    flat = owned.view(-1)
    alias = flat.view(-1)
    order = flat.float().argsort()
    forward = c is not None and getattr(c._npu_ckpt_tls, "parent", None) is not None
    if forward:
        before = dict(c._npu_ckpt_counts)

    if case == "invalid_int":
        alias.add_(0)
    if case == "invalid_float":
        scores.detach().view(-1).add_(0)
    source = scores.clone() if case == "late_source" else scores
    freq = source.new_zeros(x.numel(), dtype=torch.float32)
    if case == "abort_factory":
        raise ArithmeticError(case)
    index = flat[1:] if case == "changed_span" else flat
    ones = torch.ones_like(index, dtype=torch.float32)
    if case == "out_target":
        torch.add(freq, ones, out=freq)
    else:
        freq.scatter_add_(0, index, ones)
    if case == "abort_write":
        raise ArithmeticError(case)
    if case == "protected_alias":
        alias.add_(0)
    if case == "target_alias":
        freq = freq.view(-1).clone()
    if case == "metadata":
        freq.unsqueeze_(0).squeeze_(0)
    if forward and case in ("protected_alias", "target_alias", "metadata", "out_target"):
        require(delta(c, before).get("integer_prefix_join", 0)
                == delta(c, before).get("integer_prefix_wait", 0), ("missing conflict join", case))
    # Separate the two windows as in the original workload. The first read of
    # freq must be after a join. The second integer chain is independently gated.
    grouped = warm.index_select(0, order // 2)
    ends = freq.cumsum(0)
    if forward:
        now = delta(c, before)
        require(now.get("integer_prefix_join", 0) == now.get("integer_prefix_wait", 0),
                ("missing publication before read", case, now))
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    gathered = x.index_select(0, inverse)
    return ends + scores.float() + grouped + gathered


def verify(cnt, arm, case):
    def n(label):
        return cnt.get("integer_" + label, 0)

    eligible = arm != "b" and case not in FALLBACK
    prefix = eligible and arm in ("f", "j")
    private = eligible and arm in ("p", "j") and case not in ABORTS and case != "metadata"
    require(n("frames") == n("demand_activated") == int(eligible), (arm, case, cnt))
    require(n("scratch_write") == n("unexpected") == n("prefix_unexpected") == 0,
            (arm, case, cnt))
    if case in FALLBACK:
        require(n("demand_fallback") >= int(arm != "b"), (arm, case, cnt))
    elif case not in ABORTS:
        for key in ("ready", "replay", "joined"):
            require(cnt.get(key, 0) == 1, (arm, case, key, cnt))
    require(n("calls") == 3 * int(private) and n("retired") == int(private), (arm, case, cnt))
    require(n("prefix_wait") == n("prefix_join") == int(n("prefix_factory") > 0),
            (arm, case, cnt))
    if not prefix:
        require(n("prefix_factory") == n("prefix_write") == 0, (arm, case, cnt))
    elif case in ("invalid_int", "invalid_float", "changed_span", "late_source"):
        # A conservative implementation may invalidate the entire window.
        require(n("prefix_factory") <= 1 and n("prefix_write") == 0, (arm, case, cnt))
    else:
        require(n("prefix_factory") == (1 if case == "abort_factory" else 2),
                (arm, case, cnt))
        require(n("prefix_input") == n("prefix_factory")
                and n("prefix_mark") == n("prefix_armed") == 1, (arm, case, cnt))
        require(n("prefix_write") == int(case not in ("abort_factory", "out_target")),
                (arm, case, cnt))


def exercise(c, dev, arm, module):
    require(arm in ARMS.values() and c._int_enabled == c._int_demand == (arm != "b")
            and c._prefix_enabled == (arm in ("f", "j"))
            and c._private_only == (arm in ("p", "j")), arm)
    require(c._npu_ckpt_enable and c._npu_ckpt_bound and c._npu_ckpt_audit and
            c._npu_ckpt_progress is None and not (c._epoch or c._reuse_ready or c._scratch),
            "wrong policy")
    sample = torch.arange(256, 0, -1, dtype=torch.float32).to(dev)
    ids = torch.arange(255, -1, -1, dtype=torch.int64).to(dev)
    held = []
    for case in CASES:
        clean(c)
        ref = sample.detach().clone().requires_grad_(True)
        x = sample.detach().clone().requires_grad_(True)
        if case not in ABORTS:
            expected = task(ref, ids, case)
            expected.sum().backward()
        scope = nullcontext()
        if case == "outer_mode":
            scope = Other()
        elif case == "nondefault":
            module.synchronize()
            scope = module.stream(module.Stream(device=dev))
        before = dict(c._npu_ckpt_counts)
        with scope:
            try:
                value = c.checkpoint(lambda t, i: task(t, i, case, c), x, ids, use_reentrant=False)
            except ArithmeticError as exc:
                require(str(exc) == case and case in ABORTS, exc)
                held.append(exc)
                clean(c)
            else:
                require(case not in ABORTS, case)
                value.sum().backward()
                if case == "outer_mode":
                    require(current() is scope, "foreign mode popped")
        clean(c)
        if case == "nondefault":
            module.synchronize()
        if case not in ABORTS:
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
            torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)
        cnt = delta(c, before)
        print("PREFIX_CASE", arm, case, cnt, flush=True)
        verify(cnt, arm, case)
    require(len(held) == len(ABORTS), "missing retained exceptions")
    module.synchronize()
    print("PREFIX_CASES_OK", arm, flush=True)
