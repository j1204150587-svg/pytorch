"""CPU-only failure reproduction, exact gradient check and regression suite."""
import platform
import sys
from unittest.mock import patch

import torch

from build_storage import INPUT, ROOT, TARGET, digest, render

sys.path.insert(0, str(ROOT / "dev"))
from cpu_demand import check_all, clean, current, emit, guard_trials, load, require, scatter_trial
from storage_cases import exercise_storage


def version_guard(source, sample):
    with load(source, True) as (c, device):
        def forward(x):
            x.sort()
            q = x.argsort() // 2
            branch = current()
            q.add_(0)
            witness, = branch._allocations
            live = branch.private[c._int_key(q)]
            require(c._int_same(live, q), "live version guard lost")
            emit(case="version_guard", q=q._version, witness=witness._version, live=live._version,
                 live_eligible=c._int_same(live, q), witness_eligible=c._int_same(witness, q))
            return x.index_select(0, q)

        c.checkpoint(forward, sample, use_reentrant=False)


def failure_injection(source, sample):
    with load(source, True) as (c, device):
        original = torch.Tensor.detach
        branch = []

        def fail_witness(t):
            if t.dtype == torch.int64 and branch and current() is None:
                raise MemoryError("injected witness failure")
            return original(t)

        def forward(x):
            x.sort()
            order = x.argsort()
            branch.append(current())
            return x.index_select(0, order // 2)

        with patch.object(torch.Tensor, "detach", fail_witness):
            try:
                c.checkpoint(forward, sample, use_reentrant=False)
            except MemoryError as exc:
                require(exc.args == ("injected witness failure",), exc)
            else:
                raise AssertionError("failure swallowed")
        clean(c)
        b, = branch
        require(not b._allocations and not b.private and not b.protected, "state leaked")
        require(device.trace.count(("sync", "side_1")) == 1, device.trace)
        emit(case="witness_failure", propagated=True, trace=device.trace)


if __name__ == "__main__":
    before, after = render()
    require(TARGET.read_bytes() == after.encode(), "build the isolated overlay first")
    emit(python=platform.python_version(), torch=torch.__version__, device="cpu_with_stream_stubs",
         original=INPUT, isolated=digest(after.encode()))
    sample = torch.arange(256, 0, -1, dtype=torch.float32, requires_grad=True)
    for demand in (False, True):
        observations = []
        for fixed, source in enumerate((before, after)):
            with load(source, demand) as (c, device):
                label = f"demand{int(demand)}_fixed{fixed}"
                counts = exercise_storage(c, sample, label, fixed=bool(fixed))
                observations.append((counts, device.trace.copy()))
        require(observations[0] == observations[1], "dispatch counts or stream sequence changed")
        emit(case="registration", demand=demand, same_counts_and_stream_order=True)
        with load(after, demand) as (c, device):
            check_all(c, sample)
            if demand:
                guard_trials(c, device, sample)
        for reuse in (False, True):
            baseline = scatter_trial(before, demand, reuse)
            patched = scatter_trial(after, demand, reuse)
            require(baseline == patched, (baseline, patched))
            emit(case="scatter", demand=demand, reuse=reuse, same_counts_and_stream_order=True)
    version_guard(after, sample)
    failure_injection(after, sample)
    print("CPU_STORAGE_OK")
