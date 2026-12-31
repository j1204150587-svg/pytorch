"""Reconstruct checkpoint pairs from queue, API, device events and compute kernels."""
from collections import Counter, defaultdict
from math import ceil
from statistics import mean, median
from ingest import (MAIN, LAUNCH, STEPS, FILES, RECORD, WAIT, EVENT, Trace, csvrows,
                    digest, ns, one, packed, require, union, intersection)

FRAMES, STRIDE, COUNT = 28, 173, 96
REC, WAI = "EVENT_RECORD", "EVENT_WAIT"
HOST_REC, HOST_WAIT = EVENT[REC][1], EVENT[WAI][1]
MATRIX = ("AI_CORE", "MIX_AIC")
MS = 1_000_000
SLICES = [(0, 4), (5, 8), (9, 10), (11, 20), (21, 22), (0, 22), (23, 44),
          (45, 46), (47, 66), (67, 68), (69, 82), (83, 172), (23, 172)]


def check(tables, tag, name, actual, expected):
    if actual != expected:
        tables["issues"].append(dict(run=tag["run"], device=tag["device"], step=tag.get("step", ""),
            frame=tag.get("frame", ""), test=name, actual=packed(actual), expected=packed(expected)))
    return actual == expected


def overlap(xs, ys):
    return sum(intersection(x, y) for x in xs for y in ys) / MS


def ranges(meta):
    lanes = defaultdict(list)
    for x in sorted(meta):
        lanes[x.sid].append(x)
    require(len(lanes) == 2 and MAIN in lanes, "expected B or N main and replay", list(lanes))
    m, r = lanes[MAIN], one((v for k, v in lanes.items() if k != MAIN), "replay stream")
    for seq in (m, r):
        require(all(x.b <= y.a + 1 for x, y in zip(seq, seq[1:])), "overlapping same-stream kernels")
    require(len(r) == FRAMES*COUNT and [x.n for x in r] == [x.n for x in r[:COUNT]]*FRAMES,
            "recompute order", len(r))
    gmm = [i for i, x in enumerate(m) if x.n.endswith("_GroupedMatmul")]
    require(len(gmm) == FRAMES*6, "main GMMs", len(gmm))
    back = gmm[2*FRAMES:]
    offsets = [i-9 for i in back[::4]]
    require(back == [s+i for s in offsets for i in (9, 10, 21, 22)]
            and all(b-a == STRIDE for a,b in zip(offsets, offsets[1:])), "backward frame order")
    frames = []
    for j, start in enumerate(offsets):
        left = m[start:start+STRIDE]
        right = r[j*COUNT:(j+1)*COUNT]
        require(left[4].n.endswith("_ReduceSum") and left[5].n.endswith("_ZerosLike")
                and right[81].n.endswith("_ScatterElementsV2")
                and all(left[i].n.endswith("_MatMulV3") for i in (45, 67))
                and all(right[i].n.endswith("_GroupedMatmul") for i in (87, 92)), "anchors", j)
        frames.append((left, right))
    return m, r, frames


def coordinates(t):
    api = defaultdict(list)
    slots = defaultdict(list)
    for x in t.b["api"]:
        api[t.parents[x.key]].append(x)
    for q in t.queue:
        if q.n not in (HOST_REC, HOST_WAIT):
            continue
        slots[t.source[q.key], t.ordinal[q.key]].append(q)
        a = one(api[q.key], "event API")
        require((q.n, a.n) in ((HOST_REC, RECORD), (HOST_WAIT, WAIT)), "event API type", q,a)
        visible = t.by_q[q.key]
        require(len(visible) == 1 or (q.n == HOST_WAIT and not visible), "event multiplicity", q)
        if visible:
            require(visible[0].key == a.key, "wrong API for event", q)
    return slots


def checkpoints(t, tag, frames, slots, enabled, tables):
    """Only the per-frame *extra* events are filtered from the comparison."""
    step = tag["step"]
    side = frames[0][1][0].sid
    ignored, joins, extra, records = set(), [], [], []

    def slot(x, delta=0):
        return slots[step, t.ordinal[t.parents[x.key]] + delta]

    def visible(q):
        return t.by_q[q.key][0] if t.by_q[q.key] else None

    for j, (m, r) in enumerate(frames):
        here = dict(**tag, frame=j+1)
        entry = slot(r[0])
        names = [x.n for x in entry]
        expected = [HOST_REC, HOST_WAIT] + ([HOST_WAIT] if enabled and j else [])
        check(tables, here, "entry queue", names, expected)
        waits = [q for q in entry if q.n == HOST_WAIT and visible(q) is not None]
        check(tables, here, "entry lanes", [visible(q).sid for q in waits],
              [side] if enabled or j == 0 else [])
        check(tables, here, "main bound", [visible(q).sid for q in entry if q.n == HOST_REC], [MAIN])
        entry_wait = None
        if enabled and j and len(waits) == 1:
            ignored.add(waits[0].key)
            entry_wait = visible(waits[0])
        extra.append(entry_wait)
        after = slot(r[-1], 1)
        require([q.n for q in after] == [HOST_REC,HOST_WAIT], "join queue", here, after)
        done, join = map(visible, after)
        require(done and join and done.sid == side and join.sid == MAIN
                and r[-1].b <= done.a+1 and done.b <= join.b+1 and join.b <= m[0].a+1,
                "recompute join", here, r[-1], done, join, m[0])
        joins.append((done,join))

        # Between the queued work corresponding to main kernels 4 and 5.
        # Probe the final (unconsumed) marker as well.
        between = t.between(m[4], m[5])
        good = check(tables, here, "new marker lane and placement",
                     [(x.sid,x.n) for x in between], [(MAIN,REC)] if enabled else [])
        rec = between[0] if enabled and good else None
        records.append(rec)
        if rec:
            ignored.add(t.parents[rec.key])
            check(tables, here, "record time", m[4].b <= rec.a+1 and rec.b <= m[5].a+1, True)
        tables["frames"].append(dict(**here, first_ns=r[0].a, last_ns=r[-1].b,
            entry_cids=packed([q.key for q in entry]), visible_waits=len(waits),
            done_cid=t.parents[done.key], join_cid=t.parents[join.key],
            done_ns=done.b, join_ns=join.a, join_us=join.dt/1000,
            lead_ms=(join.a-done.b)/MS, main4_end_ns=m[4].b, main5_start_ns=m[5].a,
            marker_cid=t.parents[rec.key] if rec else "", marker_ns=rec.b if rec else ""))
    check(tables, tag, "extra events", len(ignored), 55 if enabled else 0)
    return ignored, joins, extra, records


def intervals(t, tag, frames, joins, extra, records, tables):
    rows = []
    for j in range(1, FRAMES):
        m0, r0 = frames[j-1][0], frames[j][1]
        rec, wait = records[j-1], extra[j]
        done, join = joins[j]
        here = dict(**tag, frame=j)
        if rec and wait:
            check(tables, here, "wait follows marker and precedes replay",
                  t.parents[rec.key] < t.parents[wait.key] < t.parents[r0[0].key]
                  and rec.b <= wait.b+1 and wait.b <= r0[0].a+1, True)
        m, r = [t.csv[x] for x in m0], [t.csv[x] for x in r0]
        require(len(m)==STRIDE, "incomplete main", j)
        mm = [t.csv[x] for x in m0 if t.hw[x][1] in MATRIX]
        rm = [t.csv[x] for x in r0 if t.hw[x][1] in MATRIX]
        row = dict(**here,replay_frame=j+1,main_start_ns=m[0].a,main_end_ns=m[-1].b,
            replay_start_ns=r[0].a,replay_end_ns=r[-1].b,
            marker_cid=t.parents[rec.key] if rec else "", wait_cid=t.parents[wait.key] if wait else "",
            wait_start_ns=wait.a if wait else "", wait_end_ns=wait.b if wait else "",
            gate_ms=wait.dt/MS if wait else 0, phase_ms=(r[0].a-m[0].a)/MS,
            start_after_main4_ms=(r[0].a-m[4].b)/MS,
            lead_ms=(m[-1].b-r[-1].b)/MS, join_lead_ms=(join.a-done.b)/MS,
            join_ms=join.dt/MS, pair_union_ms=union(m+r)/MS,
            pair_wall_ms=(max(m[-1].b,r[-1].b)-min(m[0].a,r[0].a))/MS,
            main_ms=union(m)/MS,replay_ms=union(r)/MS,
            overlap_ms=(union(m)+union(r)-union(m+r))/MS,
            main0_4_overlap_ms=overlap(m[:5],r),
            main9_10_matrix_ms=overlap(m[9:11],rm),
            scatter_cover_ms=overlap(m[21:23],r[81:82]),
            old_collision_ms=overlap(m[45:47],r[87:88])+overlap(m[67:69],r[92:93]),
            matrix_overlap_ms=overlap(mm,rm),
            tail_matrix_overlap_ms=overlap(mm,[x for x in rm if x.a>=r[87].a]),
            side0_80_ms=union(r[:81])/MS,side81_ms=r[81].dt/MS,
            side82_95_ms=union(r[82:])/MS)
        for lo,hi in SLICES:
            row[f"main{lo}_{hi}_ms"] = union(m[lo:hi+1])/MS
        rows.append(row)
    tables["transitions"].extend(rows)
    totals = {k: round(sum(x[k] for x in rows),9) for k in rows[0] if k.endswith("_ms")}
    return dict(transitions=len(rows),late=sum(x["lead_ms"]<0 for x in rows),
                min_lead_ms=min(x["lead_ms"] for x in rows), **totals)


def latencies(t, tag, tasks, apis, tables):
    metrics = defaultdict(list)
    for q in tasks:
        group = q.n if q.n.endswith("_event") else "non_event"
        p = t.pops[q.key]
        metrics[group,"enqueue"].append(q.dt)
        metrics[group,"signed_delay"].append(p.a-q.b)
        metrics[group,"service"].append(p.dt)
    for api in apis:
        metrics[api.n,"api"].append(api.dt)
    for (kind,metric), vals in sorted(metrics.items()):
        vals = sorted(v/1000 for v in vals)
        n = len(vals)
        tables["latency"].append(dict(**tag,kind=kind,metric=metric,count=n,
            mean_us=mean(vals),minimum_us=vals[0],p50_us=median(vals),
            p95_us=vals[ceil(.95*n)-1],p99_us=vals[ceil(.99*n)-1],maximum_us=vals[-1]))


def inventory(t, tag, meta, ignored, tables):
    step = tag["step"]
    physical = t.by_step[step]
    tasks = [q for q in t.queue if t.source[q.key]==step]
    apis = [x for x in t.b["api"] if t.source[t.parents[x.key]]==step]
    services = [x for x in t.b["dequeue"] if t.source[x.key]==step]
    comm = [x for x in t.b["comm"] if t.source[t.parents[x.key]]==step]
    counts = Counter(a.n for a in apis)
    require([x.key for x in tasks] == [x.key for x in services], "queue service order")
    expected = (["hcom_allReduce"] if step==4 else []) + ["hcom_alltoall"] + [
                "hcom_alltoallv"]*3 + ["hcom_allReduce","hcom_allGather"]
    check(tables,tag,"collective schedule",[t.comm[x][0] for x in comm],expected)
    check(tables,tag,"kernel step",sorted({t.source[t.parents[x.key]] for x in meta}),[step])
    check(tables,tag,"kernel count", len(meta), 12602+(tag["device"]-6)+(step==4))
    latencies(t, tag, tasks, apis, tables)
    def work(x):
        return t.ordinal[t.parents[x.key]],t.hw[x]
    def kernels(x):
        return x.sid, t.ordinal[t.parents[x.key]], meta[x], t.mix[x]
    def keep(x):
        return x.key not in ignored and x.n != "Enqueue@destroy_event"
    signature = dict(non_event_queue=[q.n for q in tasks if not q.n.endswith("_event")],
        normalized_queue=[q.n for q in tasks if keep(q)],
        non_event_api=[(t.ordinal[t.parents[x.key]],x.n) for x in apis if x.n not in (RECORD,WAIT)],
        normalized_api=[(t.ordinal[t.parents[x.key]],x.n) for x in apis if t.parents[x.key] not in ignored],
        collective=[(t.ordinal[t.parents[x.key]],t.comm[x]) for x in comm],
        kernels=[kernels(x) for x in sorted(meta,key=t.order)])
    streams = defaultdict(list)
    for x in physical:
        streams[x.sid].append(x)
    for sid, seq in sorted(streams.items()):
        data = [x for x in seq if x.n not in EVENT]
        ks = [x for x in data if x in meta]
        require(ks == sorted(ks,key=t.order), "per-stream kernel order", tag, sid)
        suffix = "_s"+str(sid)
        signature["work"+suffix] = [work(x) for x in data]
        signature["normalized_physical"+suffix] = [work(x) for x in seq if t.parents[x.key] not in ignored]
        signature["kernels"+suffix] = [kernels(x) for x in ks]
        tables["streams"].append(dict(**tag, stream=sid, physical=len(seq), non_event=len(data),
            kernels=len(ks), record=sum(x.n==REC for x in seq), wait=sum(x.n==WAI for x in seq),
            type_counts=packed(Counter(t.hw[x][1] for x in seq)), raw_sha=digest([work(x) for x in seq]),
            work_sha=digest(signature["work"+suffix]), kernels_sha=digest(signature["kernels"+suffix])))
    counts_row = dict(**tag, non_event=len(signature["non_event_queue"]), enqueue=len(tasks),
        destroy=sum(q.n=="Enqueue@destroy_event" for q in tasks), hostargs=counts[LAUNCH[0]],
        handle=counts[LAUNCH[1]], copies=counts[LAUNCH[2]], comm=len(comm),
        record_api=counts[RECORD], wait_api=counts[WAIT],
        record=sum(x.n==REC for x in physical), wait=sum(x.n==WAI for x in physical),
        physical=len(physical), work=sum(x.n not in EVENT for x in physical))
    for label,seq in signature.items():
        tables["signatures"].append(dict(**tag, key=label, n=len(seq), sha256=digest(seq)))
    tables["counts"].append(counts_row)


def process(run, device, files, enabled, tables):
    t = Trace(files[FILES[0]])
    groups = t.kernels(files[FILES[1]], device)
    timing = list(csvrows(files[FILES[2]]))
    require([int(v["Step"])+1 for v in timing] == list(STEPS), "step CSV")
    slots = coordinates(t)
    # Communication subtasks have no reliable queue step. Preserve the complete
    # three-step sequence per physical lane instead of guessing boundaries.
    ctask = defaultdict(list)
    for x in t.b["ctask"]:
        ctask[x.sid].append(t.ctask[x])
    tag = dict(run=run,device=device)
    for name, seq in (("comm_tasks",sorted(ctask.items())),("aten",[x.n for x in t.b["aten"]])):
        tables["signatures"].append(dict(**tag,step=0,key=name,n=len(seq),sha256=digest(seq)))
    for step, stage in zip(STEPS,timing):
        here = dict(**tag,step=step)
        meta = groups[step]
        main, replay, frames = ranges(meta)
        ignored, joins, waits, marks = checkpoints(t,here,frames,slots,enabled,tables)
        totals = intervals(t,here,frames,joins,waits,marks,tables)
        inventory(t,here,meta,ignored,tables)
        require(int(stage["Device_id"])==device, "step device")
        whole = union(t.csv[x] for x in meta)/MS
        row = dict(**here, frames=len(frames), main_stream=MAIN, replay_stream=replay[0].sid,
            main_kernels=len(main), replay_kernels=len(replay), kernels=len(meta),
            union_ms=whole, trace_union_ms=union(meta)/MS, outside_pairs_ms=whole-totals["pair_union_ms"],
            stage_ms=ns(stage["Stage"])/MS, computing_ms=ns(stage["Computing"])/MS,
            free_ms=ns(stage["Free"])/MS, **totals)
        tables["steps"].append(row)
