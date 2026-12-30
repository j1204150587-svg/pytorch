"""Common tests for PyTorch checkpoint. B, S and T all retain replay and backpressure."""
import warnings

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode as current


def require(ok, thing):
    if not ok:
        raise AssertionError(thing)


def clean(c):
    require(current() is None and getattr(c._npu_ckpt_tls, "parent", None) is None,
            "checkpoint frame or dispatch mode leaked")


def changed(c, before):
    return {k: n - before.get(k, 0) for k, n in c._npu_ckpt_counts.items()
            if n != before.get(k, 0)}


def check_integer(counts, **expected):
    for key, value in expected.items():
        require(counts.get("integer_" + key, 0) == value, (key, value, counts))


def inverse(order):
    inv = torch.empty_like(order)
    inv.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    return inv


def op(x, kind):
    warm = x.sort().values  # trigger the demand hook before producing order
    order = x.argsort()
    n = x.numel()
    out = warm.new_zeros(1 if kind == "out_resize" else n, dtype=torch.float32)
    if kind in ("out_same", "out_resize"):
        src = warm.detach()
        result = torch.index_select(src, 0, order, out=out)
        require(result.shape == src.shape == out.shape, ("index_select shape", out.shape))
        return warm + out
    ones = torch.ones_like(order, dtype=torch.float32)
    if kind == "view":
        out = out.view(-1)
    if kind == "observed":
        out.add_(2.)
    if kind == "grad":
        ones = x
    if kind == "meta_before":
        out.unsqueeze_(0).squeeze_(0)
    out.scatter_add_(0, order, ones)
    if kind == "abort":
        raise ZeroDivisionError
    if kind == "conflict":
        ones.zero_()
    if kind == "meta_after":
        out.unsqueeze_(0).squeeze_(0)
    v = warm.index_select(0, order // 2)
    z = out.cumsum(0)  # join the scratch write before the next protected interval
    if kind == "invalidate":
        alias = order.view(-1)
    inv = inverse(order)
    if kind == "invalidate":
        # A write through a view must first join the side read. No ready
        # record may survive for the next empty_like/copy_ pair.
        branch = current()
        key = order.untyped_storage()._cdata
        if branch is not None:
            require(key in branch.produced and key in branch.protected, "missing protected read")
        alias.zero_()
        if branch is not None:
            require(key not in branch.produced and not branch.protected and not branch.private,
                    "write failed to join and invalidate")
        updated = torch.empty_like(order)
        updated.copy_(order)
        v = v + warm.index_select(0, updated)
    routed = x.index_select(0, inv)
    if kind == "late":
        # This origin output follows both the scratch wait and the first join.
        # Its own read needs another wait, even if order was already covered.
        late = (-x).argsort()
        routed = routed + x.index_select(0, inverse(late))
    return v + routed + z + ones


def verify(case, arm, cnt, success):
    on, epoch = arm != "b", arm == "t"
    write = int(on and case in {"regular", "late", "invalidate", "conflict",
                                "abort", "meta_after"})
    meta = int(on and case.startswith("meta_"))
    inverse_count = int(on and not meta and not case.startswith("out_") and
                        case != "abort") * (1 + int(case == "late"))
    covered = int(epoch and write and inverse_count > 0)
    reads = inverse_count if write else 0
    waits = reads - covered
    check_integer(cnt, frames=int(on), demand_activated=int(on), unexpected=0,
                  scratch_wait=write, scratch_write=write, rebind_fallback=meta,
                  calls=write + (3 if write else 1) * inverse_count,
                  join=write + inverse_count, input=reads, wait=waits,
                  epoch_covered=covered, epoch_advance=(write + waits) if epoch else 0)
    if case.startswith("out_") and on:
        require(cnt.get("integer_scratch_fresh", 0) >= 1, ("no fresh target", cnt))
    if success:
        for k in ("ready", "replay", "joined"):
            require(cnt.get(k, 0) == 1, (k, cnt))


def exercise(c, sample, arm, device):
    require(arm in ("b", "s", "t"), arm)
    require(c._scratch == c._int_enabled == c._int_demand == (arm != "b"), arm)
    require(c._epoch == (arm == "t") and not c._reuse_ready, arm)
    require(c._npu_ckpt_enable and c._npu_ckpt_bound and c._npu_ckpt_audit, arm)
    require(not c._IntBranch._scratch_inplace(torch.ops.aten.index_select.out._schema),
            "out= accepted")
    require(c._IntBranch._scratch_inplace(torch.ops.aten.scatter_add_.default._schema),
            "in-place scatter rejected")
    held = []
    for case in ("regular", "view", "observed", "grad", "conflict", "out_same",
                 "out_resize", "meta_before", "meta_after", "late", "invalidate",
                 "abort", "regular"):
        clean(c)
        ref = sample.detach().clone().requires_grad_(True)
        x = sample.detach().clone().requires_grad_(True)
        eager_error = None
        with warnings.catch_warnings(record=True) as reports:
            warnings.simplefilter("always")
            if case != "abort":
                try:
                    expected = op(ref, case)
                except RuntimeError as exc:
                    if case != "out_resize" or sample.device.type != "npu":
                        raise
                    eager_error = (type(exc), str(exc).splitlines()[0])
                else:
                    expected.sum().backward()
                    if case.startswith("out_"):
                        sorted_values = sample.detach().sort().values
                        functional = sorted_values + sorted_values.index_select(0, sample.argsort())
                        torch.testing.assert_close(expected.detach(), functional, rtol=0, atol=0)
            before = dict(c._npu_ckpt_counts)
            try:
                val = c.checkpoint(lambda t: op(t, case), x, use_reentrant=False)
            except ZeroDivisionError as exc:
                require(case == "abort", case)
                held.append(exc)
            except RuntimeError as exc:
                if eager_error is None or type(exc) != eager_error[0]:
                    raise
                require(str(exc).splitlines()[0] == eager_error[1], (eager_error, str(exc)))
                held.append(exc)
                print("OUT_RESIZE_BACKEND_LIMIT", arm, eager_error[1], flush=True)
            else:
                require(case != "abort" and eager_error is None, case)
                val.sum().backward()
                torch.testing.assert_close(val, expected, rtol=0, atol=0)
                torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)
        clean(c)
        cnt = changed(c, before)
        print("CASE", arm, case, "warnings", len(reports), cnt, flush=True)
        for message in dict.fromkeys(str(w.message).splitlines()[0] for w in reports):
            print("CASE_WARNING", arm, case, message, flush=True)
        verify(case, arm, cnt, case != "abort" and eager_error is None)
    require(any(isinstance(e, ZeroDivisionError) for e in held), "missing retained exception")
    device.synchronize()
    before = dict(c._npu_ckpt_counts)
    with device.stream(device.Stream(device=sample.device)):
        val = c.checkpoint(lambda t: t.sort().values, sample, use_reentrant=False)
    device.synchronize()
    torch.testing.assert_close(val, sample.sort().values, rtol=0, atol=0)
    clean(c)
    cnt = changed(c, before)
    check_integer(cnt, frames=0, scratch_write=0, demand_activated=0,
                  demand_fallback=int(arm != "b"), epoch_advance=0, epoch_covered=0)
    print("CASE", arm, "nondefault", cnt, flush=True)
    print("EPOCH_CASES_OK", arm, flush=True)
