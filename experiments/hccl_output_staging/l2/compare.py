"""Offline 3+3 Qwen3 AllGather temporary output control / candidate comparison."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import mean
import tarfile
from typing import NamedTuple

RANKS = ("rank000", "rank001")
STEPS = (4, 5, 6)
NEED = ("trace_view.json", "kernel_details.csv")
OPTIONAL = "step_trace_time.csv"
# These are offline landmarks only. Never feed them into a dispatch path.
N = 1_504_745_640
MAIN, COMM, AUX = 47, 45, 13
COPY = "aclnnInplaceCopy_TensorMoveAiCore_TensorMove"
ZERO = "aclnnInplaceZero_ZerosLikeAiCore_ZerosLike"
ACL = ("AscendCL@aclrtLaunchKernelWithHostArgs", "Runtime@KernelLaunchWithHandle",
       "AscendCL@aclrtMemcpyAsync")
EVENT = {"EVENT_WAIT": "AscendCL@aclrtStreamWaitEvent", "EVENT_RECORD": "AscendCL@aclrtRecordEvent"}
META = ("Name", "Type", "Accelerator Core", "Block Num", "Mix Block Num",
        "Input Shapes", "Input Data Types", "Input Formats",
        "Output Shapes", "Output Data Types", "Output Formats")
TIMES = ("kernel_union_ms", "pre_ag_ms", "input_copy_ms", "ag_ms", "sio_ms", "aux_ms",
         "copyback_ms", "ag_to_wait_end_ms", "cast_to_wait_ms", "cast_start_to_wait_ms",
         "cast_to_resume_ms", "cast_to_both_writes_ms", "cast_to_wait_free_ms", "cast_to_both_writes_free_ms",
         "ag_enqueue_us", "ag_queue_wait_us", "ag_node_us", "ag_launch_lead_ms")


def require(ok, *why):
    if not ok:
        raise ValueError(why)


def one(items, *why):
    xs = list(items)
    require(len(xs) == 1, *why, "expected one", len(xs), xs[:2])
    return xs[0]


def ns(t):
    return round(Decimal(str(t)) * 1000)


def pack(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False)


def digest(x):
    return sha256(pack(x).encode()).hexdigest()


class Span(NamedTuple):
    a: int
    b: int
    tid: int
    name: str
    cid: int
    task: int

    @property
    def ms(self):
        return (self.b - self.a) / 1e6

    def inside(self, other):
        return self.tid == other.tid and other.a <= self.a and self.b <= other.b+1


def union(items, lo=0, hi=10**24):
    last = total = 0
    for x in sorted(items):
        total += max(0, min(x.b, hi) - max(x.a, lo, last))
        last = max(last, x.b)
    return total/1e6


def csvrows(data):
    return csv.DictReader(io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig"))


def input_data(root, archive, runs, inputs):
    """Index sources by basename, allowing a preview without manifests or step CSV."""
    hashes = {}
    for folder in (root, root/"refs", root/"evidence"):
        for file in ("traces.sha256", "results.sha256"):
            path = folder/file
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                h, name = line.split("  ", 1)
                name = name.removeprefix("./")
                require(hashes.setdefault(name, h) == h, "conflicting manifest", name)
    sources = {}
    pending = {(r, k, f) for r in runs for k in RANKS for f in NEED}

    def add(name, src):
        parts = name.removeprefix("./").split("/")
        if parts[-1] not in (*NEED, OPTIONAL):
            return
        for i in range(len(parts)-2):
            if parts[i] in runs and parts[i+1] in RANKS:
                key = (parts[i], parts[i+1], parts[-1])
                require(key not in sources, "duplicate input", key)
                sources[key] = ("/".join(parts[i:]), src)
                pending.discard(key)
                return

    def read(key, arc):
        name, loc = sources[key]
        data = loc.read_bytes() if isinstance(loc, Path) else arc.extractfile(loc).read()
        h = sha256(data).hexdigest()
        require(name not in hashes or hashes[name] == h, "manifest mismatch", name)
        inputs.append(dict(file=name, sha256=h, verified=name in hashes))
        return data

    arc = tarfile.open(archive, "r:gz") if archive else None
    try:
        if arc:
            for m in arc:
                if m.isfile():
                    add(m.name, m)
        for r in runs:
            for k in RANKS:
                for d in (root, root/"refs", root/"evidence"):
                    folder = d/r/k
                    if not folder.is_dir():
                        continue
                    for f in (*NEED, OPTIONAL):
                        if (r, k, f) not in sources:
                            for path in folder.rglob(f):
                                add(path.relative_to(d).as_posix(), path)
        require(not pending, "missing mandatory inputs", sorted(pending))
        for r in runs:
            for k in RANKS:
                data = {f: read((r, k, f), arc) for f in (*NEED, OPTIONAL) if (r, k, f) in sources}
                yield r, 6+RANKS.index(k), data
                del data
    finally:
        if arc:
            arc.close()


def parse(raw):
    events = json.loads(raw)
    if isinstance(events, dict):
        events = events["traceEvents"]
    pid = {x["pid"]: x["args"]["name"] for x in events if x.get("name") == "process_name"}
    keep = defaultdict(list)
    hw, launch, ctask, comm, pops = {}, {}, {}, {}, {}
    for x in events:
        if x.get("ph") != "X":
            continue
        n, args = x["name"], x.get("args") or {}
        proc, cat = pid[x["pid"]], x.get("cat")
        if proc == "Ascend Hardware":
            group = "hw"
        elif proc == "Communication":
            if n.startswith("hcom_"):
                group = "comm"
            elif "stream id" in args:
                group = "ctask"
            else:
                continue
        elif proc == "CANN" and n in (*ACL, *EVENT.values(), "Node@launch"):
            group = "acl" if n in ACL else "launch"
        elif proc == "Overlap Analysis" and n in ("Free", "Communication(Not Overlapped)"):
            group = "free" if n == "Free" else "exposed"
        elif cat in ("enqueue", "dequeue"):
            group = cat
        elif cat == "cpu_op" and n.startswith("aten::"):
            group = "aten"
        elif n in ("c10d::_allgather_base_", "jagged_input_and_h2d", "optimizer_step"):
            group = n
        elif n.startswith("ProfilerStep#"):
            group = "steps"
        else:
            continue
        a = ns(x["ts"])
        s = Span(a, a+ns(x["dur"]), int(args.get("stream id", x["tid"])), n,
                 int(args.get("correlation_id", args.get("connection_id", -1))),
                 int(args.get("Task Id", args.get("task id", -1))))
        keep[group].append(s)
        if group == "hw":
            require(s.tid == args.get("Physic Stream Id", s.tid), "physical stream mismatch", s)
            hw[s] = (n, args.get("Task Type"), args.get("size(B)"), args.get("operation"))
        elif group == "ctask":
            ctask[s] = (s.tid, n, args["size(Byte)"], args["src rank"], args["dst rank"],
                        args["link type"], args["transport type"])
        elif group == "comm":
            comm[s] = (n.split("__")[0], args["count"], args["data_type"], args["rank_size"],
                       args["alg_type"], args.get("relay"), args.get("retry"))
        elif group == "launch":
            require(s.cid not in launch, "duplicate CANN anchor", s)
            launch[s.cid] = s
        elif group == "dequeue":
            pops[s.cid] = s
    del events
    for key in keep:
        keep[key].sort(key=lambda x: x.cid if key == "enqueue" else x.a)
    eq = {x.cid: x for x in keep["enqueue"]}
    require(len(eq) == len(keep["enqueue"]) == len(pops) == len(keep["dequeue"]) and
            eq.keys() == pops.keys(), "incomplete task queue")
    require(len(hw) == len(keep["hw"]) and len(ctask) == len(keep["ctask"]),
            "duplicate hardware or HCCL task")
    require([int(x.name[13:])+1 for x in keep["steps"]] == list(STEPS), "expected 3+3")
    return keep, hw, launch, ctask, comm, pops, eq


def kernels(keep, raw, device):
    index = {(x.a, x.tid, x.task): x for x in keep["hw"] if x.name not in EVENT}
    grouped = defaultdict(dict)
    for r in csvrows(raw):
        if r["Name"].startswith("hcom_"):
            continue
        require(int(r["Device_id"]) == device, "device mismatch", device, r["Device_id"])
        key = ns(r["Start Time(us)"]), int(r["Stream ID"]), int(r["Task ID"])
        s = index.pop(key)
        require(s.name == r["Name"] and abs(ns(r["Duration(us)"])-(s.b-s.a)) <= 1,
                "kernel CSV / trace mismatch", s)
        grouped[int(r["Step Id"])+1][s] = tuple(r[k] for k in META)
    require(sorted(grouped) == list(STEPS), "kernel steps")
    unmatched = [x for x in index.values() if x.name not in ("NOTIFY_WAIT", "NOTIFY_RECORD",
        "PROFILING_ENABLE", "PROFILING_DISABLE", "PLACE_HOLDER_SQE", "MEMCPY_ASYNC")]
    require(not unmatched, "unmatched hardware", unmatched[:3])
    return grouped


def link(x, launch, pops, eq):
    node = launch[x.cid]
    pop = one((p for p in pops.values() if node.inside(p)), x, "dequeue")
    q = eq[pop.cid]
    require(pop.name == q.name.replace("Enqueue@", "Dequeue@"), "queue correlation", q, pop)
    return node, pop, q


def segments(tag, ag, hw, ctask, out, issues):
    """Match HCCL records back to physical DMA using connection, stream, task and time."""
    copies = defaultdict(list)
    stream_sigs = defaultdict(list)
    records = {(x.tid, x.task): x for x in ctask if ag.a-1 <= x.a < ag.b and x.name == "Memcpy"}
    children = sorted(x for x in hw if x.cid == ag.cid)
    main = [x for x in children if x.tid == COMM]
    require(main and abs(main[0].a-ag.a) <= 1 and abs(main[-1].b-ag.b) <= 1, tag, "AG endpoints")
    for x in children:
        if x.name != "MEMCPY_ASYNC" or hw[x][2] == 4:
            continue
        other = records.pop((x.tid, x.task))
        require(abs(x.a-other.a) <= 1 and abs(x.b-other.b) <= 1, tag, "DMA clock mismatch")
        sig = ctask[other]
        rank = tag["device"]-6
        lane = "sio" if sig[5] == "SIO" else "local" if x.tid == COMM else "aux"
        expected = (AUX if lane == "aux" else COMM, "Memcpy", hw[x][2], rank,
                    1-rank if lane == "sio" else rank, "SIO" if lane == "sio" else "ON_CHIP", "SDMA")
        if sig != expected:
            issues.append(f"{tag} unexpected HCCL copy {sig}")
        copies[lane].append(x)
        stream_sigs[x.tid].append(sig)
    require(not records and all(len(copies[k]) == 29 for k in ("sio", "local", "aux")), tag, "AG pieces")
    for i in range(29):
        size = min(100*2**20, 2*N-i*100*2**20)
        row = dict(**tag, chunk=i+1, size_bytes=size)
        for k in ("local", "sio", "aux"):
            x = copies[k][i]
            require(hw[x][2] == size, "chunk size", tag, k, x)
            row.update({k+"_stream": x.tid, k+"_task": x.task, k+"_ns": x.a,
                        k+"_us": (x.b-x.a)/1000})
        out["segments"].append(row)
    return ({k+"_ms": sum(x.b-x.a for x in copies[k])/1e6 for k in ("local", "sio", "aux")},
            digest(stream_sigs))


def call(tag, role, x, launch, pops, eq, out):
    node, pop, q = link(x, launch, pops, eq)
    # Communication uses a display lane, not the physical stream. segments() verifies the latter.
    stream = COMM if role == "allgather" else x.tid
    out["links"].append(dict(**tag, role=role, device_name=x.name, stream=stream,
        trace_tid=x.tid, task=x.task,
        connection=x.cid, queue=q.cid, queue_name=q.name, enqueue_ns=q.a, enqueue_end_ns=q.b,
        dequeue_ns=pop.a, dequeue_end_ns=pop.b, acl_name=node.name, acl_ns=node.a,
        acl_end_ns=node.b, device_ns=x.a, device_end_ns=x.b, enqueue_us=(q.b-q.a)/1000,
        wait_us=max(0, pop.a-q.b)/1000, service_us=(pop.b-pop.a)/1000, node_us=(node.b-node.a)/1000,
        launch_lead_ms=(x.a-node.b)/1e6, device_ms=x.ms))
    return node, pop, q


def transitions(tag, keep, hw, cast, wait, w2, nxt, after, inp, out):
    # The following step's first INT64 AllToAll can absorb an earlier local completion.
    m = [x for x in hw if x.tid == MAIN and x.name == "EVENT_WAIT" and
         x.a <= nxt.b and x.b >= nxt.a and x.b >= nxt.b-1]
    stem = min(m, key=lambda x: x.b) if m else None
    if not stem:
        # With late launch, the return wait can begin after the collective finishes.
        stem = next((x for x in keep["hw"] if x.tid == MAIN and x.name == "EVENT_WAIT"
                     and nxt.b <= x.a < after.a), None)
    require(stem and inp.a >= wait.a and stem.b <= after.a+1 and nxt.a >= inp.b,
            tag, "first lookup wait not observed")
    sub = [x for x in hw if x.tid == 44 and x.cid == nxt.cid and x.name == "NOTIFY_WAIT"]
    returned = max(stem.b, nxt.b)
    out["next"].append(dict(**tag, next_step=tag["step"]+1, prior_cast_end_ns=cast.b,
        prior_wait_end_ns=wait.b, writes_end_ns=w2.b, input_start_ns=inp.a, input_end_ns=inp.b,
        input_ms=inp.ms, input_to_comm_ms=(nxt.a-inp.b)/1e6, first_comm_ns=nxt.a,
        first_comm_end_ns=nxt.b, first_comm_ms=nxt.ms, first_notify_wait_ms=union(sub, nxt.a, nxt.b),
        first_main_wait_ms=stem.ms, first_main_wait_end_ns=stem.b,
        first_to_second_start_ms=(after.a-nxt.a)/1e6, second_comm_ms=after.ms,
        cast_to_first_return_ms=(returned-cast.b)/1e6,
        cast_to_second_end_ms=(after.b-cast.b)/1e6, writes_to_first_return_ms=(returned-w2.b)/1e6,
        cast_to_return_free_ms=union(keep["free"], cast.b, returned),
        input_free_ms=union(keep["free"], inp.a, inp.b)))


def process(run, device, data, candidate, out, issues):
    """Report actual placement even if the candidate misses, changes stream or waits too late."""
    keep, hw, launch, ctask, comm, pops, eq = parse(data[NEED[0]])
    grouped = kernels(keep, data[NEED[1]], device)
    stamp = dict(run=run, device=device)
    step_rows = {int(x["Step"])+1: x for x in csvrows(data[OPTIONAL])} if OPTIONAL in data else {}
    ags = [x for x in keep["comm"] if x.name.startswith("hcom_allGather")]
    inputs = keep["jagged_input_and_h2d"]
    scopes = keep["c10d::_allgather_base_"]
    ops = [comm[x][0] for x in keep["comm"]]
    expected = ["hcom_allReduce"]+["hcom_alltoall", "hcom_alltoallv", "hcom_alltoallv",
                "hcom_alltoallv", "hcom_allReduce", "hcom_allGather"]*3
    require(len(ags) == len(scopes) == len(inputs) == 3 and ops == expected, stamp, "HCCL sequence")
    require(not step_rows or sorted(step_rows) == list(STEPS), "step CSV rows", stamp)
    for x in comm:
        sig = comm[x]
        if sig[3:5] != (2, "RING-RING-NHR") or sig[5:] != ("no", "no"):
            issues.append(f"{stamp} HCCL algorithm, retry or rank size changed {sig}")
    expect = candidate and device == 6
    dropped, drop_eq, drop_acl, drop_aten = set(), set(), set(), set()
    streams, dma = {}, []
    for j, (step, ag, scope, cpu) in enumerate(zip(STEPS, ags, scopes, keep["steps"])):
        tag = dict(**stamp, step=step)

        def test(ok, why):
            if not ok:
                issues.append(f"{tag} {why}")

        def report(role, x):
            return call(tag, role, x, launch, pops, eq, out)

        meta = grouped[step]
        all_kernels = sorted(meta)
        main = [x for x in all_kernels if x.tid == MAIN]
        i = one((i for i, x in enumerate(main) if x.name == "ApplyAdamW1"), tag, "ApplyAdamW1")
        cast = main[i+1]
        w1, w2 = [x for x in all_kernels if x.name == ZERO and meta[x][8] == '"3009491280"']
        require(cast.name.endswith("_CastAiCore_Cast") and cast.b <= ag.a+1, tag, "Cast")
        test(w1.tid == w2.tid == MAIN and w2.a >= w1.b-1 and w1.a >= ag.b-1, "writes changed")
        test(cpu.a <= scope.a < scope.b <= cpu.b and comm[ag][1:3] == (N, "BFP16"), "AG scope or message")
        test(len(all_kernels) == 12602 + (step == 4) + (device == 7) + expect,
             "unexpected physical kernel count")
        total, chunk_hash = segments(tag, ag, hw, ctask, out, issues)
        dma.append(chunk_hash)
        agnode, agpop, agq = report("allgather", ag)
        test(agq.name == "Enqueue@HcclAllGather" and agq.inside(scope), "AG enqueue not in c10d")
        waits = [x for x in keep["hw"] if x.tid == MAIN and x.name == "EVENT_WAIT"
                 and cast.b-1 <= x.b <= w1.a+1 and x.b >= ag.b-1]
        wait = one(waits, tag, "original HCCL wait on main stream")
        _, _, waitq = report("return_wait", wait)
        _, _, wq = report("first_zero", w1)
        test(waitq.name == "Enqueue@wait_event" and agq.cid < waitq.cid < wq.cid and
             wait.b <= w1.a+1, "return wait order changed")
        records = sorted(x for x in hw if x.tid == COMM and x.name == "EVENT_RECORD"
                         and ag.b-1 <= x.a and x.b <= w1.a+1)
        test(len(records) == 2, f"post AG record count {len(records)}")
        record_qs = [report("comm_record", r)[2] for r in records]
        test(all(agq.cid < q.cid < waitq.cid and q.name == "Enqueue@record_event"
                 for q in record_qs), "completion event enqueue order")
        moves = [x for x in all_kernels if x.name == COPY and meta[x][5] == f'"{N}"'
                 and meta[x][8] == f'"{N}"' and meta[x][6] == meta[x][9] == "DT_BF16"
                 and meta[x][7] == meta[x][10] == "ND"]
        test(len(moves) == int(expect or device == 7), f"staging copy count {len(moves)}")
        stage = back = backq = None
        copy_apis = []
        move = moves[0] if len(moves) == 1 else None
        if move:
            role = "input_copy" if device == 7 else "copyback"
            node, pop, q = report(role, move)
            test(q.name == "Enqueue@aclnnInplaceCopy" and q.inside(scope), "copy outside AG scope")
            if device == 7:
                stage = move
                test(stage.tid == MAIN and cast.b <= stage.a+1 and stage.b <= ag.a+1
                     and q.cid < agq.cid, "rank 1 input staging moved")
            else:
                back, backq = move, q
                test(expect, "unexpected output copy in B")
                test(back.tid == COMM, f"output copy on stream {back.tid}, expected {COMM}")
                test(ag.b <= back.a+1 and back.b <= wait.b+1 and back.b <= w1.a+1,
                     "output copy not completed before original wait")
                test(agq.cid < q.cid < waitq.cid and agpop.b <= pop.a+1,
                     "output copy queue order changed")
                test(any(back.b <= r.a+1 and q.cid < rq.cid and r.b <= wait.b+1
                         for r, rq in zip(records, record_qs)), "missing post-copy completion record")
                copy_apis = [x for x in keep["acl"] if x.inside(pop)]
                test(len(copy_apis) == 1 and copy_apis[0].name == ACL[0] and copy_apis[0].inside(node),
                     "copy must submit one HostArgs")
                if expect and len(copy_apis) == 1:
                    dropped.add(back)
                    drop_eq.add(q.cid)
                    drop_acl.add(copy_apis[0])
        body = [x for x in keep["aten"] if x.inside(scope)]
        test(sum(x.name == "aten::copy_" for x in body) == int(expect or device == 7),
             "ATen copy count in c10d")
        if expect and backq:
            test(any(x.name == "aten::copy_" and backq.inside(x) for x in body), "copy_ queue linkage")
            allowed = {"aten::empty", "aten::empty_like", "aten::empty_strided", "aten::narrow",
                       "aten::slice", "aten::as_strided", "aten::view", "aten::copy_", "aten::record_stream"}
            test(all(x.name in allowed for x in body), f"unexpected c10d ATen { [x.name for x in body] }")
            drop_aten.update(x for x in body if x.name in allowed)
        test([x for x in main[i+2:] if x.a < w1.a] == ([stage] if stage else []),
             "unexpected main-stream kernel between Cast and first write")
        free = union(keep["free"], cast.b, wait.b)
        row = dict(**tag, kernels=len(all_kernels), kernel_union_ms=union(all_kernels),
            c10d_aten=pack([x.name for x in body]), c10d_us=(scope.b-scope.a)/1000,
            algorithm=comm[ag][4], ag_count=comm[ag][1], ag_dtype=comm[ag][2],
            cast_start_ns=cast.a, cast_end_ns=cast.b, pre_ag_ms=(ag.a-cast.b)/1e6,
            input_copy_ms=stage.ms if stage else 0, ag_ns=ag.a, ag_end_ns=ag.b, ag_ms=ag.ms,
            ag_conn=ag.cid, ag_enqueue_us=(agq.b-agq.a)/1000,
            ag_queue_wait_us=max(0, agpop.a-agq.b)/1000, ag_node_us=(agnode.b-agnode.a)/1000,
            ag_launch_lead_ms=(ag.a-agnode.b)/1e6, **total, dma_sha=chunk_hash,
            copyback_ms=back.ms if back else 0, copyback_stream=back.tid if back else "",
            copyback_bytes=2*N if back else 0,
            copyback_hostargs_us=copy_apis[0].ms*1000 if len(copy_apis) == 1 else "",
            copyback_start_ns=back.a if back else "", copyback_end_ns=back.b if back else "",
            copyback_after_ag_us=(back.a-ag.b)/1000 if back else "",
            before_return_enqueue=(backq.cid < waitq.cid) if backq else "",
            before_record_count=sum(back.b <= r.a+1 for r in records) if back else "",
            wait_start_ns=wait.a, wait_end_ns=wait.b, wait_ms=wait.ms,
            ag_to_wait_end_ms=(wait.b-ag.b)/1e6, cast_to_wait_ms=(wait.b-cast.b)/1e6,
            cast_start_to_wait_ms=(wait.b-cast.a)/1e6, resume_ns=w1.a, writes_end_ns=w2.b,
            cast_to_resume_ms=(w1.a-cast.b)/1e6, cast_to_both_writes_ms=(w2.b-cast.b)/1e6,
            cast_to_wait_free_ms=free, cast_to_both_writes_free_ms=union(keep["free"], cast.b, w2.b),
            ag_exposed_ms=union(keep["exposed"], ag.a, ag.b),
            stage_ms="", stage_computing_ms="", stage_free_ms="", step_free_delta_ns="",
            all_input_free_ms="", stage_no_input_free_ms="")
        test(abs(row["ag_exposed_ms"]-ag.ms) <= 0.00001, "AG not fully exposed")
        if step_rows:
            ref = step_rows[step]
            lo = cpu.a + ns(ref["Preparing"])
            hi = lo + ns(ref["Stage"])
            row["stage_ms"] = (hi-lo)/1e6
            row["stage_computing_ms"] = ns(ref["Computing"])/1e6
            row["stage_free_ms"] = union(keep["free"], lo, hi)
            row["step_free_delta_ns"] = round(row["stage_free_ms"]*1e6)-ns(ref["Free"])
            row["all_input_free_ms"] = sum(union(keep["free"], max(lo,p.a), min(hi,p.b)) for p in inputs)
            row["stage_no_input_free_ms"] = row["stage_free_ms"]-row["all_input_free_ms"]
            test(int(ref["Device_id"]) == device and abs(row["step_free_delta_ns"]) <= 1000,
                 "step CSV Free mismatch")
        out["windows"].append(row)
        if step < 6:
            nxt, after = keep["comm"][7+6*j:9+6*j]
            transitions(tag, keep, hw, cast, wait, w2, nxt, after, inputs[j+1], out)
        for sid in sorted({x.tid for x in all_kernels}):
            seq = [x for x in all_kernels if x.tid == sid]
            filtered = [meta[x] for x in seq if x not in dropped]
            out["streams"].append(dict(**tag, stream=sid, count=len(seq), kept=len(filtered),
                raw_sha=digest([meta[x] for x in seq]), filtered_sha=digest(filtered)))
            if filtered:
                streams[step, sid] = digest(filtered)

    physical = {}
    for sid in sorted({x.tid for x in hw}):
        seq = [x for x in keep["hw"] if x.tid == sid]
        filtered = [hw[x] for x in seq if x not in dropped]
        out["physical"].append(dict(**stamp, stream=sid, count=len(seq), kept=len(filtered),
            raw_sha=digest([hw[x] for x in seq]), filtered_sha=digest(filtered)))
        if filtered:
            physical[sid] = digest(filtered)
    filtered = dict(aten=[x.name for x in keep["aten"] if x not in drop_aten],
        queue=[x.name for x in keep["enqueue"] if x.cid not in drop_eq],
        non_event=[x.name for x in keep["enqueue"] if x.cid not in drop_eq and not x.name.endswith("_event")],
        acl=[x.name for x in keep["acl"] if x not in drop_acl],
        comm=[comm[x] for x in keep["comm"]], physical=sorted(physical.items()),
        streams=sorted(streams.items()), dma=dma)
    count = Counter(x.name for x in keep["acl"])
    raw = dict(**stamp, kernels=sum(map(len, grouped.values())), physical=len(hw),
            enqueue=len(eq), non_event=sum(not x.name.endswith("_event") for x in eq.values()),
            hostargs=count[ACL[0]], handle=count[ACL[1]], copies=count[ACL[2]],
            comm=len(comm), aten=len(keep["aten"]), raw_aten_sha=digest([x.name for x in keep["aten"]]),
            aten_in_temp_scope=len(drop_aten), removed_kernels=len(dropped), removed_queue=len(drop_eq),
            removed_acl=len(drop_acl), **{k+"_sha": digest(v) for k, v in filtered.items()})
    out["submitted"].append(raw)
    if (len(filtered["non_event"]), *[filtered["acl"].count(n) for n in ACL]) != (
            33944+3*(device-6), 37804+3*(device-6), 3, 2160-(device-6)):
        issues.append(f"{stamp} unexpected 3-step baseline submission counts")
    return filtered


def keyed(rows, run, device):
    return {x["step"]: x for x in rows if x["run"] == run and x["device"] == device}


def add_pair(row, field, left, right):
    row["control_"+field] = left
    row["candidate_"+field] = right
    row["saved_"+field] = left-right


def compare(base, cand, seq, out, threshold, self_check, issues):
    summary = dict(control=base, candidate=cand, self_check=self_check)
    for device in (6, 7):
        a, b = seq[base,device], seq[cand,device]
        tag = dict(control=base, candidate=cand, device=device)
        row = dict(**tag)
        for k, xs in a.items():
            ys = b[k]
            row["same_"+k] = xs == ys
            if xs != ys:
                i = next((j for j, (x,y) in enumerate(zip(xs,ys)) if x != y), min(len(xs), len(ys)))
                issues.append(f"{tag} {k} mismatch at {i}. {len(xs)} vs {len(ys)}. "
                              f"{xs[max(i-2,0):i+3]} vs {ys[max(i-2,0):i+3]}")
        submitted = [one((x for x in out["submitted"] if x["device"] == device and x["run"] == r),
                         "submission summary") for r in (base,cand)]
        for k in ("physical", "kernels", "enqueue", "non_event", "hostargs", "copies", "handle",
                  "comm", "aten"):
            diff = submitted[1][k] - submitted[0][k]
            row[k+"_delta"] = diff
            want = 3 if not self_check and device == 6 and k in (
                "physical", "kernels", "enqueue", "non_event", "hostargs") else 0
            if k != "aten" and diff != want:
                issues.append(f"{tag} {k} delta {diff}, expected {want}")
        for table, fields in (("windows", TIMES), ("next", (
                "input_ms", "input_to_comm_ms", "first_comm_ms", "first_notify_wait_ms",
                "first_main_wait_ms", "second_comm_ms", "cast_to_first_return_ms",
                "cast_to_second_end_ms", "writes_to_first_return_ms"))):
            groups = [keyed(out[table], r, device) for r in (base,cand)]
            for k in fields:
                add_pair(row, k, *(mean(x[k] for x in g.values()) for g in groups))
        out["checks"].append(row)
    # The gate uses the slower rank for each endpoint and each step, before taking means.
    for table, fields in (("windows", ("cast_to_wait_ms", "cast_to_both_writes_ms")),
                          ("next", ("cast_to_first_return_ms", "cast_to_second_end_ms"))):
        for k in fields:
            g = [{step: max(keyed(out[table], r, d)[step][k] for d in (6,7))
                  for step in (STEPS if table == "windows" else STEPS[:-1])} for r in (base,cand)]
            for step in g[0]:
                row = dict(control=base, candidate=cand, step=step, metric=k)
                add_pair(row, "slow_ms", g[0][step], g[1][step])
                out["slow"].append(row)
            add_pair(summary, k, *(mean(x.values()) for x in g))
    summary["window_pass"] = all(
        summary["saved_"+k] >= threshold if not self_check else summary["saved_"+k] == 0
        for k in ("cast_to_wait_ms", "cast_to_both_writes_ms"))
    out["gates"].append(summary)
    return summary


def report(out, summary, result, check):
    def emit(name, payload):
        path = result/name
        if check:
            require(path.read_bytes() == payload, "saved result differs", path)
        else:
            path.write_bytes(payload)
    if not check:
        result.mkdir(exist_ok=True, parents=True)
    for name, rows in out.items():
        require(rows, "no output", name)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        emit("j_"+name+".csv", buf.getvalue().encode("utf-8"))
    emit("j_summary.json", (json.dumps(summary, indent=2, allow_nan=False)+"\n").encode("utf-8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--runs", nargs="+", default=["db", "dj"], help="one or more control candidate pairs")
    cli.add_argument("--self-check", action="store_true", help="same control twice, e.g. --runs db db")
    cli.add_argument("--out", type=Path, default=Path("l2/replay"))
    cli.add_argument("--check", action="store_true", help="replay and check existing bytes without writing")
    args = cli.parse_args()
    require(len(args.runs) % 2 == 0 and all(r and r not in (".", "..") and
            all(c.isalnum() or c in "_-." for c in r) for r in args.runs), "invalid run names")
    pairs = list(zip(args.runs[::2], args.runs[1::2]))
    require(all((a == b) == args.self_check for a,b in pairs), "self-check uses paired identical names")
    candidates = set() if args.self_check else set(args.runs[1::2])
    require(not candidates.intersection(args.runs[::2]), "same run used as both candidate and control")
    runs = list(dict.fromkeys(args.runs))
    out, seq, issues = defaultdict(list), {}, []
    for run, device, data in input_data(args.root, args.archive, runs, out["inputs"]):
        seq[run,device] = process(run, device, data, run in candidates, out, issues)
        del data
        print(run, device, "processed", flush=True)
    for run in runs:
        for step in STEPS[:-1]:
            first, second = [keyed(out["next"], run, d)[step] for d in (6,7)]
            row = dict(run=run, step=step, next_step=step+1)
            for k in ("prior_cast_end", "prior_wait_end", "writes_end", "input_start", "input_end",
                      "first_comm", "first_comm_end", "first_main_wait_end"):
                row[k+"_7_minus_6_ms"] = (second[k+"_ns"]-first[k+"_ns"])/1e6
            out["arrival"].append(row)
    gates = [compare(a, b, seq, out, 7.0, args.self_check, issues) for a,b in pairs]
    verified = all(x["verified"] for x in out["inputs"])
    steps = len(out["inputs"]) == 6*len(runs)
    ok = not issues and all(x["window_pass"] for x in gates)
    summary = dict(self_check=args.self_check, verified_inputs=verified, complete_step_csv=steps,
                   gate_ms=None if args.self_check else 7.0, gates=gates, structural_pass=not issues,
                   issues=issues, diagnostic_pass=ok,
                   verified_level2_pass=ok and not args.self_check and verified and steps)
    report(out, summary, args.out, args.check)
    print(json.dumps(summary, indent=2))
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
