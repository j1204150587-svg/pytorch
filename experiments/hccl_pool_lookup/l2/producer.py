"""Read the same-thread c10d scope directly from the original Level2 trace."""
from collections import defaultdict
from decimal import Decimal
import json
from math import ceil
from statistics import mean, median
from typing import NamedTuple

MEM = "AscendCL@aclrtGetMemInfo"
SCOPE = "c10d::_allgather_base_"
AG = "Enqueue@HcclAllGather"
COPY = "Enqueue@aclnnInplaceCopy"
ACL = "AscendCL@aclrtLaunchKernelWithHostArgs"
HCCL = "AscendCL@hcom_allGather_"
STEPS = (4, 5, 6)


def need(ok, *args):
    if not ok:
        raise ValueError(args)


def one(xs, *why):
    a = list(xs)
    need(len(a) == 1, *why, len(a), a[:3])
    return a[0]


def ns(value):
    return round(Decimal(str(value))*1000)


class Stamp(NamedTuple):
    a: int
    b: int
    tid: int
    name: str
    key: int

    def inside(self, scope):
        return self.tid == scope.tid and scope.a <= self.a and self.b <= scope.b+1

    @property
    def us(self):
        return (self.b - self.a)/1000


def points(group):
    vals = sorted(x for x in group if x != "")
    if not vals:
        return {}
    return dict(n=len(vals), mean=mean(vals), minimum=vals[0], p50=median(vals),
                p95=vals[ceil(.95*len(vals))-1], p99=vals[ceil(.99*len(vals))-1],
                maximum=vals[-1])


def producers(run, device, blob, out, submissions):
    data = json.loads(blob)
    if isinstance(data, dict):
        data = data["traceEvents"]
    pid = {x["pid"]:x["args"]["name"] for x in data if x.get("name") == "process_name"}
    by = defaultdict(list)
    for x in data:
        name = x.get("name", "")
        if x.get("ph") != "X":
            continue
        submissions.ingest(x, pid[x["pid"]])
        if name not in (
                MEM, SCOPE, AG, COPY, HCCL, ACL, "aten::empty", "aten::copy_",
                "Dequeue@aclnnInplaceCopy", "Dequeue@HcclAllGather") and not name.startswith("ProfilerStep#"):
            continue
        if name in (MEM, HCCL, ACL):
            need(pid[x["pid"]] == "CANN", name, x)
        a = ns(x["ts"])
        v = x.get("args") or {}
        s = Stamp(a, a+ns(x["dur"]), x["tid"], name,
                  v.get("correlation_id", v.get("connection_id", -1)))
        by["steps" if name.startswith("ProfilerStep#") else name].append(s)
    del data
    for rows in by.values():
        rows.sort()
    need(len(by[SCOPE]) == len(by["steps"]) == len(by[AG]) == len(by[HCCL]) == 3, run, device)
    seen = set()
    for step, scope, prof in zip(STEPS, by[SCOPE], by["steps"]):
        tag = dict(run=run, device=device, step=step)
        need(scope.inside(prof) and int(prof.name[13:])+1 == step, tag)
        def inside(name, frame=scope):
            return [x for x in by[name] if x.inside(frame)]
        query = inside(MEM)
        seen.update(query)
        empty, copy, move = inside("aten::empty"), inside("aten::copy_"), inside(COPY)
        ag = one(inside(AG), tag, AG)
        pop = one((p for p in by["Dequeue@HcclAllGather"] if p.key == ag.key), tag, "AG dequeue")
        hccl = one(inside(HCCL, pop), tag, HCCL)
        need(len(empty) == len(copy) == len(move) == int(device == 7), tag, "input staging")
        need(len(query) <= 1 and (not query or query[0].b <= ag.a), tag, "memory API")
        mem = query[0] if query else None
        t = sum(s.us for s in query)
        row = dict(**tag, producer=scope.tid, consumer=pop.tid, start_ns=scope.a, end_ns=scope.b,
            c10d_us=scope.us, mem_calls=len(query), get_mem_info_us=t,
            mem_share_pct=t*100/scope.us, non_mem_us=round(scope.us-t, 6),
            mem_start_ns=mem.a if mem else "", mem_end_ns=mem.b if mem else "",
            before_mem_us=(mem.a-scope.a)/1e3 if mem else "",
            after_mem_us=(scope.b-mem.b)/1e3 if mem else "",
            mem_to_empty_us="", start_to_empty_us="", empty_ns="", empty_us="", aten_copy_us="",
            start_to_copy_enqueue_us="", copy_cid="", copy_hostargs_ns="", copy_hostargs_us="",
            start_to_ag_enqueue_us=(ag.a-scope.a)/1e3, ag_cid=ag.key, ag_enqueue_ns=ag.a,
            ag_enqueue_us=ag.us, after_ag_enqueue_us=(scope.b-ag.b)/1e3,
            ag_signed_queue_wait_us=(pop.a-ag.b)/1e3, ag_service_us=pop.us,
            hccl_acl_ns=hccl.a, hccl_acl_end_ns=hccl.b, hccl_acl_us=hccl.us)
        if move:
            cpu, q, alloc = copy[0], move[0], empty[0]
            need((not mem or mem.b <= alloc.a) and alloc.b <= cpu.a and
                 q.inside(cpu) and q.b <= ag.a, tag, "copy order")
            p = one((p for p in by["Dequeue@aclnnInplaceCopy"] if p.key == q.key), tag, "copy dequeue")
            api = one(inside(ACL, p), tag, ACL)
            row.update(mem_to_empty_us=(alloc.a-mem.b)/1e3 if mem else "",
                start_to_empty_us=(alloc.a-scope.a)/1e3, empty_ns=alloc.a, empty_us=alloc.us,
                aten_copy_us=cpu.us, start_to_copy_enqueue_us=(q.a-scope.a)/1e3, copy_cid=q.key,
                copy_hostargs_ns=api.a, copy_hostargs_us=api.us)
        out["producer"].append(row)
    for v in by[MEM]:
        out["queries"].append(dict(run=run, device=device, tid=v.tid, connection=v.key,
            start_ns=v.a, end_ns=v.b, get_mem_info_us=v.us, in_c10d=v in seen))
    return submissions.finish(run, device, by["steps"], out)


def distributions(out):
    groups = defaultdict(list)
    for row in out["producer"]:
        for k, v in row.items():
            if v != "" and k.endswith(("_us", "_pct")):
                groups[row["run"], row["device"], "producer", k].append(v)
    for row in out["links"]:
        for k in ("enqueue_us", "wait_us", "service_us", "node_us", "launch_lead_ms", "device_ms"):
            groups[row["run"], row["device"], row["role"], k].append(row[k])
    for (run, device, source, metric), vals in sorted(groups.items()):
        out["latency"].append(dict(run=run, device=device, source=source, metric=metric,
            per_step=len(vals)/3, **points(vals)))
