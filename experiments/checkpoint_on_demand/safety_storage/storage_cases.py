"""Real forward/backward and storage identity checks shared by CPU and NPU."""
import json
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode as current

from demand_cases import ExpectedFailure, require


def exercise_storage(c, sample, label, *, fixed=True):
    """On a hardware device only run the fixed overlay. Always forward record_stream."""
    require(fixed or sample.device.type == "cpu", "bug reproduction is CPU-only")
    counts = c._npu_ckpt_counts
    result = {}
    for case in ("view", "detach", "original", "double", "writes", "held"):
        before = dict(counts)
        calls, branches = [], []
        keys = {}
        original_record = torch.Tensor.record_stream

        def record(t, stream):
            calls.append((stream, c._int_key(t)))
            return original_record(t, stream)

        def forward(t, inspect=False):
            t.sort()  # demand trigger
            order = t.argsort()
            q = order // 2
            if inspect:
                b = current()
                require(isinstance(b, c._IntBranch) and not b.disabled, case)
                branches.append(b)
                keys.update(q=c._int_key(q), order=c._int_key(order))
                require(keys["q"] in b.private and keys["order"] in b.protected, case)

            if case == "writes":
                q.add_(0)
                q.add_(0)
                if inspect:
                    require(c._int_same(b.private.get(keys["q"]), q), "in-place version guard changed")
            elif case == "original":
                u = q.view(-1)
                q.add_(0)  # make the original the last writable alias
                q.data = order
                q = u
            else:
                if case == "double":
                    z = q + 0
                    if inspect:
                        keys["z"] = c._int_key(z)
                    v = z.detach()
                    v.data = order
                u = q.detach() if case == "detach" else q.view(-1)
                u.data = order
            if inspect:
                require(len(set(keys.values())) == len(keys), keys)
                require(c._int_key(q) == keys["q"], "original private storage lost")
                if fixed:
                    witnesses = b._allocations
                    expected = [v for name, v in keys.items() if name != "order"]
                    require([c._int_key(w) for w in witnesses] == expected, keys)
                    require(all(w._cdata != q._cdata for w in witnesses), "visible TensorImpl")
            if case == "held":
                raise ExpectedFailure(case)
            return t.index_select(0, q)

        def run(t):
            return forward(t, torch._C._current_graph_task_id() == -1)

        x = sample.detach().clone().requires_grad_(True)
        held = None
        with patch.object(torch.Tensor, "record_stream", record):
            try:
                out = c.checkpoint(run, x, use_reentrant=False)
            except ExpectedFailure as exc:
                require(case == "held" and exc.args == (case,), exc)
                held = exc
        require(len(branches) == 1, (case, len(branches)))
        b, = branches
        require(not b.private and not b.protected and not getattr(b, "_allocations", []), case)
        require(current() is None and getattr(c._npu_ckpt_tls, "parent", None) is None, case)
        names = {v: k for k, v in keys.items()}
        origin = [names[k] for stream, k in calls if stream == b.origin and k in names]
        side = [names[k] for stream, k in calls if stream == b.side and k in names]
        wanted = [k for k in keys if k != "order"]
        bad = not fixed and case != "writes"
        require(side == ["order"], (case, side))
        require(origin == (["order"] * len(wanted) if bad else wanted), (case, origin, wanted))
        if case == "held":
            require(held is not None and held.__traceback__ is not None, case)
            held.__traceback__ = None
        else:
            out.sum().backward()
            ref = sample.detach().clone().requires_grad_(True)
            expected = forward(ref)
            expected.sum().backward()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)

        diff = {k: v - before.get(k, 0) for k, v in counts.items() if v != before.get(k, 0)}
        for key in ("input", "join", "wait", "frames"):
            require(diff.get("integer_" + key) == 1, (case, diff))
        require(diff.get("integer_calls") == dict(writes=3, original=2, double=2).get(case, 1), diff)
        require(diff.get("integer_demand_activated", 0) == int(c._int_demand), diff)
        require(not any(diff.get("integer_" + k) for k in
                        ("fallback", "rebind_fallback", "unexpected", "demand_fallback")), diff)
        if case != "held":
            require(diff.get("replay") == diff.get("joined") == 1, diff)
        result[case] = diff
        print(json.dumps(dict(label=label, case=case, expected=wanted, origin=origin, side=side,
                              registration="EXPECTED_FAILURE" if bad else "OK",
                              check="exception_cleanup" if case == "held" else "output_grad_exact",
                              counts=diff), sort_keys=True), flush=True)
    return result
