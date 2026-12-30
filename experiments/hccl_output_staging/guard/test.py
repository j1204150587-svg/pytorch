"""Run under the existing two-rank NPU 6/7 runner: python3 guard/test.py OUTDIR."""
import contextlib
import gc
import json
import os
from pathlib import Path
import re
import sys

import torch
import torch.distributed as dist

from cases import cases, check


@contextlib.contextmanager
def native_log(fp):
    """Bracket C++ fprintf(stderr) per rank and preserve its exact output in the job log."""
    sys.stderr.flush()
    start = fp.tell()
    fd = os.dup(2)
    data = {}
    try:
        os.dup2(fp.fileno(), 2)
        yield data
    finally:
        sys.stderr.flush()
        os.dup2(fd, 2)
        os.close(fd)
        fp.seek(start)
        raw = fp.read()
        data["text"] = raw.decode("utf-8", errors="replace")
        data["range"] = [start, fp.tell()]
        sys.stderr.write(data["text"])
        sys.stderr.flush()


def block_reference(device, dtype, index, owner, n):
    # Finite, exactly representable values. Both the block boundaries and the
    # pseudo-random interior vary between ranks and consecutive calls.
    generator = torch.Generator().manual_seed(1234 + 2 * index + owner)
    host = torch.randint(-100, 101, (min(n, 1 << 24),), dtype=torch.int8, generator=generator)
    return host.to(dtype=dtype).to(device)


def blocks(t, ref):
    for i, part in enumerate(t.split(ref.numel())):
        sample = ref[:part.numel()]
        sample[:8].fill_(110 + i)
        # A short final slice ends inside the reusable reference. Never
        # overwrite the interior used later to verify earlier full blocks.
        if part.numel() == ref.numel():
            sample[-8:].fill_(-110 - i)
        yield i, part, sample


def verify_part(t, ref, case, owner):
    for i, part, expected in blocks(t, ref):
        check(torch.equal(part, expected), (case, "contents", owner, i))


def identity(t):
    return (t.untyped_storage()._cdata, t.data_ptr(), t.storage_offset(),
            tuple(t.shape), tuple(t.stride()), t.dtype, t.device, t.requires_grad)


def allocate(name, n, rank, device):
    dtype = torch.float16 if name == "fp16" else torch.bfloat16
    kw = dict(device=device, dtype=dtype)
    prefix = {"aligned_offset": 256, "unaligned_offset": 32}.get(name, 0)
    other = name == "same_storage_other_range"
    # Input in the same storage but wholly OUTSIDE the destination. Never
    # call HCCL with a partially overlapping or incorrect in-place slot.
    third = ((2 * n + 255) // 256 + 1) * 256
    total = third + n + 256 if other else prefix + 2 * n + (256 if prefix or name == "aligned80" else 0)
    storage = torch.empty(total, **kw)
    storage.fill_(-233)
    out = storage if total == 2 * n else storage.narrow(0, prefix, 2 * n)
    out.fill_(-217)
    if name == "separate_input":
        src = torch.empty(n, **kw)
    elif other:
        src = storage.narrow(0, third, n)
    else:
        src = out.narrow(0, rank * n, n)
    edges = []
    if name == "aligned80":
        edges = [storage[2 * n:]]
    if prefix:
        edges = [storage[:prefix], storage[prefix + 2 * n:]]
    if other:
        edges = [storage[2 * n:third], storage[third + n:]]
    if name == "matrix":
        src, out = src.view(2, -1), out.view(4, -1)
    return src, out, edges


def guard_case(index, spec, rank, enabled, device, native):
    name, size, eligible = spec
    n = size // 2
    src, out, edges = allocate(name, n, rank, device)
    local = out.view(-1)[rank * n:(rank + 1) * n]
    remote = out.view(-1)[(1 - rank) * n:(2 - rank) * n]
    local_alias = (src.untyped_storage()._cdata == out.untyped_storage()._cdata
                   and src.data_ptr() == local.data_ptr())
    check(local_alias == (name not in ("separate_input", "same_storage_other_range")), name)
    check(src.nbytes == size and out.nbytes == 2 * size, name)
    check(out.data_ptr() % 512 == (64 if name == "unaligned_offset" else 0), name)
    if local_alias:
        check(src.data_ptr() % 512 == (out.data_ptr() + rank * size) % 512, name)
    refs = [block_reference(device, out.dtype, index, r, n) for r in (0, 1)]
    for _, dst, sample in blocks(src.view(-1), refs[rank]):
        dst.copy_(sample)
    if name in ("grad_input", "no_grad"):
        src = src.detach().requires_grad_(True)
    # Observe version increments for both the original objects and views.
    aliases = (src, out, local, remote)
    before = [identity(x) for x in aliases]
    versions = [x._version for x in aliases]
    async_op = name == "async"
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    allocated = torch.npu.memory_allocated()
    with native_log(native) as audit:
        with (torch.inference_mode() if name == "inference" else torch.set_grad_enabled(name != "no_grad")):
            work = dist.all_gather_into_tensor(out, src, async_op=async_op)
        if async_op:
            check(work is not None, name)
            future = work.get_future()
            check(work.wait(), "async wait failed")
        else:
            check(work is None, "synchronous API returned a Work")
        # Enqueue on the caller stream BEFORE a device sync, scalar extraction,
        # storage inspection or verification. Tail reads must see the copy-back.
        if name.startswith("recycle"):
            # One allocation matching the transport scratch, immediately reused
            # and released. No attempt to force OOM or monopolize the device.
            poison = torch.empty(2 * n + 32, dtype=out.dtype, device=device)
            poison.fill_(-199)
            del poison
        head = remote[:4096].clone()
        tail = remote[-4096:].clone()
        torch.npu.synchronize()
        if async_op:
            for values in (future.wait(), work.result()):
                check(len(values) == 1 and identity(values[0])[:7] == before[1][:7],
                      "future or Work exposed a different destination")
            check(work.is_completed(), "async incomplete")
    peak = torch.npu.max_memory_allocated()
    after = [x._version for x in aliases]
    current = [identity(x) for x in aliases]
    # c10d may attach an autograd edge to the output of the grad_input control.
    # Require the original address and metadata, then compare this edge across arms.
    for a, b in zip(before, current):
        check(a[:-1] == b[:-1] and (a[-1] == b[-1] or name == "grad_input"),
              (name, "storage or metadata changed", a, b))
    check(torch.equal(head, remote[:4096]) and torch.equal(tail, remote[-4096:]),
          (name, "immediate consumer saw stale data"))
    for owner, part in enumerate(out.view(-1).split(n)):
        verify_part(part, refs[owner], name, owner)
    if not local_alias:
        verify_part(src.view(-1), refs[rank], name, rank)
    for edge in edges:
        check(torch.equal(edge, torch.full_like(edge, -233)), (name, "canary"))
    hits = re.findall(r"NPU_OUTPUT_HIT\s+device=(\d+)", audit["text"])
    old = re.findall(r"NPU_STAGE_HIT\s+device=(\d+)", audit["text"])
    expected = int(enabled and eligible and rank == 0)
    check(hits == [str(rank)] * expected and audit["text"].count("NPU_OUTPUT_HIT") == expected,
          (name, "output hit mismatch", hits, expected))
    if expected:
        hit = next(line for line in audit["text"].splitlines() if "NPU_OUTPUT_HIT" in line)
        fields = dict(re.findall(r"(\w+)=(\d+)", hit))
        for k, v in (("bytes", size), ("shift", 64), ("slot", rank)):
            check(fields.get(k) == str(v), (name, k, fields))
    if eligible:
        check(old == [str(rank)] * rank, (name, "R must still stage the unaligned input", old))
    return dict(name=name, rank=rank, shard_bytes=size, dtype=str(out.dtype),
                grad_before=[v[-1] for v in before], grad_after=[v[-1] for v in current],
                shape=list(out.shape), out_offset=out.storage_offset(), out_mod512=out.data_ptr() % 512,
                src_mod512=src.data_ptr() % 512, same_local_slot=local_alias,
                versions_before=versions, versions_after=after, delta=[b-a for a, b in zip(versions, after)],
                async_checked=async_op, immediate=True, full_check=True, canaries=len(edges),
                stage_input_hits=len(old), stage_output_hits=len(hits), stderr_range=audit["range"],
                allocated_before=allocated, peak=peak, peak_delta=peak - allocated)


def main():
    check(len(sys.argv) == 2, "python3 guard/test.py OUTDIR")
    env = os.environ
    rank = int(env["LOCAL_RANK"])
    check(rank in (0, 1) and int(env["WORLD_SIZE"]) == 2 and int(env["RANK"]) == rank, "two local ranks")
    check(env["ASCEND_RT_VISIBLE_DEVICES"] == "6,7", "use the existing guarded 6,7 runner")
    for key in ("TORCH_NPU_HCCL_STAGE_INPUT", "TORCH_NPU_HCCL_STAGE_AUDIT"):
        check(env.get(key) == "1", key)
    switch = env.get("TORCH_NPU_HCCL_STAGE_OUTPUT", "0")
    check(switch in ("0", "1"), "output switch")
    check(torch.__version__.startswith("2.10."), torch.__version__)
    import torch_npu
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    torch.manual_seed(1234)
    path = Path(sys.argv[1])
    path.mkdir(parents=True, exist_ok=True)
    report = path / f"rank{rank}.json"
    check(not report.exists(), f"existing report {report}")
    rows = []
    state = dict(rank=rank, torch=torch.__version__, pta=torch_npu.__version__, output=int(switch),
                 devices=env["ASCEND_RT_VISIBLE_DEVICES"], cpus=sorted(os.sched_getaffinity(0)),
                 pid=os.getpid(), cases=rows, passed=False)
    report.write_text(json.dumps(state, indent=2))
    dist.init_process_group(backend="hccl")
    try:
        dist.barrier()
        torch.npu.synchronize()
        origin = torch.npu.default_stream(device)
        other = torch.npu.Stream(device=device)
        check(origin == torch.npu.current_stream(device) and other != origin, "stream precondition")
        with (path / f"rank{rank}.stderr").open("x+b", buffering=0) as native:
            for index, spec in enumerate(cases()):
                name = spec[0]
                # Keep the final three iterations back-to-back with allocator
                # cache reuse. Earlier cases use different sizes and layouts.
                if not name.startswith("recycle"):
                    torch.npu.empty_cache()
                stream = other if name == "other_stream" else origin
                start = torch.npu.memory_allocated()
                with torch.npu.stream(stream):
                    check(torch.npu.current_stream(device) == stream, name)
                    row = guard_case(index, spec, rank, switch == "1", device, native)
                check(torch.npu.current_stream(device) == origin, "stream leaked")
                gc.collect()
                torch.npu.synchronize()
                row["live_before_case"] = start
                row["live_after_case"] = torch.npu.memory_allocated()
                row["reserved_after_case"] = torch.npu.memory_reserved()
                check(row["live_after_case"] - start < spec[1], (name, "a shard or more retained", row))
                rows.append(row)
                report.write_text(json.dumps(state, indent=2))
                print(f"OUTPUT_GUARD_CASE rank={rank} name={name} hits={row['stage_output_hits']} "
                      f"delta={row['delta']} peak_delta={row['peak_delta']}", flush=True)
        dist.barrier()
        torch.npu.synchronize()
    finally:
        dist.destroy_process_group()
    state["passed"] = True
    report.write_text(json.dumps(state, indent=2))
    hits = sum(r["stage_output_hits"] for r in rows)
    print(f"OUTPUT_GUARD_OK rank={rank} output={switch} cases={len(rows)} hits={hits}", flush=True)


if __name__ == "__main__":
    main()
