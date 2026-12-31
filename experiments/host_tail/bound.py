"""Reconcile historical Q67 Level2 gaps against launch and synchronization dependencies.
Do not use this diagnostic to replace profiler times or to infer event handles.
"""
import argparse
import bisect
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "Qwen3-MoE-Infra67-private"
DEMAND = ROOT.with_name("Qwen3-MoE-Infra67-demand")
SCRATCH = ROOT.with_name("Qwen3-MoE-Infra67-scratch")
PIN = [
    (ROOT / "l2/ingest.py", "fe85d86cffe74c733d82ec25064752b16287c23bc685dbdda65b88fd1c3c6d43"),
    (DEMAND / "evidence/gap67.py", "2762b8f04d7228af348038259fe02822420883ef13729ef827c2f88adab6c014"),
    (DEMAND / "dispatch_budget/replay.py", "663931f62c7fd028f427e46042648f6e1c5849d9b987e93eb2b005c7164c57c5"),
    (ROOT.with_name("Qwen3-MoE-Infra67-index") / "native/NPUCachingAllocator.cpp",
     "bd606e4ecd8a03f90351cdc5ca4aed785cc7f67c3f01d16f4233a27622017e14"),
]
if not __debug__:
    raise ValueError("Run with assertions enabled")
for path, digest in PIN:
    assert sha256(path.read_bytes()).hexdigest() == digest, path
sys.path[:0] = [str(p.parent) for p, _ in PIN[:3]]
from ingest import csvrows, sources
import gap67 as g
import replay as d

PINS = SimpleNamespace(
    archive=ROOT / "preview.tgz", manifest=ROOT / "refs/traces.sha256", self_test=False,
    archive_sha256="dc71b6b88a35e653d45d1b2f2b767ddb565a5156f836d0186d9b3f34f9c4bda0",
    manifest_sha256="1c8107d09996d635f12fd8ccde6cd68ff4dc99f9f9440b9db43b2b6b5de5e7e4")
HELD = SimpleNamespace(history=SCRATCH, self_test=True)
SYNC = "AscendCL@aclrtSynchronize"
QUERY = "AscendCL@aclrtQueryEventStatus"
ANCHOR = (
    ("Stream", "Cat", "ConcatD_ConcatD"),
    ("DeviceWithTimeout", "InplaceIndexCopy", "ScatterUpdateAiCore_ScatterUpdate"),
    ("Stream", "LogicalOr", "LogicalOrAiCore_LogicalOr"),
    ("StreamWithTimeout", "GtScalar", "GreaterAiCore_Greater"),
    ("StreamWithTimeout", "LtScalar", "LessAiCore_Less"),
    ("DeviceWithTimeout", "InplaceZero", "ZerosLikeAiCore_ZerosLike"),
)
RATES = (25, 50, 100)
SCALE = 1_000_000
PRIMARY = 50


def ceildiv(a, b):
    return -(-a // b)


class Clock:
    """Device time t corresponds to host time t - offset(t).

    The unknown offset is Lipschitz in device time, rate ppm. Intersect all
    lower and upper cones using integer arithmetic. No fitted time or guess
    based on the nearest event. A bound on change is a sensitivity assumption.
    """
    def __init__(self, lowers, uppers, rate):
        self.lower = lowers
        self.rate = rate
        self.times = [t for t, val in uppers]
        assert self.times == sorted(self.times) and lowers and uppers
        self.left = []
        self.right = []
        for t, u in uppers:
            val = u * SCALE - t * rate
            self.left.append(min(self.left[-1], val) if self.left else val)
        for t, u in reversed(uppers):
            val = u * SCALE + t * rate
            self.right.append(min(self.right[-1], val) if self.right else val)
        self.right.reverse()
        self.slack = min((self.upper(t) - v * SCALE) // SCALE for t, v in lowers)

    def upper(self, t):
        i = bisect.bisect_right(self.times, t)
        return min(self.left[i-1] + t*self.rate if i else 10**32,
                   self.right[i] - t*self.rate if i < len(self.times) else 10**32)

    def window(self, a, b):
        lo = max(v * SCALE - abs(t-a)*self.rate for t, v in self.lower)
        hi = self.upper(a)
        assert lo <= hi
        delta = (b-a)*self.rate
        return (lo-delta)//SCALE, ceildiv(hi+delta, SCALE)


def limits(a, b, x, y, lo, hi, rate):
    # min and max duration of [x,y) inside [a,b), for offsets in [lo,hi].
    # The outer interval is capped by duration with the maximum permitted stretch.
    upper = max(0, min(b, y+hi) - max(a, x+lo))
    # Minimum is bounded by the four possible pairs of intersecting edges.
    lower = max(0, min(b-a, (y-x)*SCALE//(SCALE+rate), b-x-hi, y+lo-a))
    return lower, min(upper, ceildiv((y-x)*SCALE, SCALE-rate))


def launches(e, flows):
    """Upper anchors only for an unambiguous single Runtime child of Node@launch."""
    links = {}
    upper = []
    for q in e.idx["hw"].rows:
        api = e.by_conn.get(q.key)
        if not api or flows.get((q.a,q.tid)) != (api.a, api.tid) or api.name != "Node@launch":
            continue
        if not q.name.startswith("aclnn"):
            continue
        nested = [v for v in e.idx["cann"].inside(api.a, api.b)
                  if v.tid == api.tid and v.name == "Runtime@LaunchKernelV2"
                  and api.a <= v.a <= v.b <= api.b]
        if len(nested) != 1:
            continue
        rt, = nested
        upper.append((q.a, q.a-rt.a))
        if q.tid != 47:
            continue
        dq = [v for v in e.idx["dequeue"].inside(api.a, api.a+1)
              if v.tid == api.tid and v.a <= api.a <= api.b <= v.b]
        if len(dq) == 1:
            links[dq[0].key] = (q, api, rt, dq[0])  # Last subkernel by device start.
    return links, upper


def syncs(e, w, inp, links, key, out):
    apis = [v for v in e.idx["cann"].inside(inp.b, w.b)
            if v.name.startswith(SYNC) and v.name != SYNC+"Event"]
    assert len(apis) == len(ANCHOR), (key, apis)
    bounds = []
    for (name, op, kernel), s in zip(ANCHOR, apis):
        assert s.name == SYNC+name and s.tid == inp.tid
        prev = e.idx["dequeue"].previous(s.a)
        while prev.name == "Dequeue@destroy_event":
            prev = e.idx["dequeue"].previous(prev.a)
        eq = e.enq[prev.key]
        assert prev.key in links, (key, s, prev,eq)
        q, api, rt, dq = links[prev.key]
        assert q.tid == 47 and q.name == "aclnn"+op+"_"+kernel
        assert prev == dq and dq.name == "Dequeue@aclnn"+op
        assert eq.tid == s.tid and eq.b <= s.a and dq.b <= s.a
        assert e.idx["enqueue"].previous(s.a, s.tid) == eq
        assert all(v.name == "Dequeue@destroy_event" for v in e.idx["dequeue"].inside(s.a,s.b)), (s, e.idx["dequeue"].inside(s.a,s.b)[:3])
        assert q.b-eq.a > -500_000
        record = dict(**key, prior=op, sync=name, tid=s.tid, stream=q.tid, cid=eq.key,
                      connection=q.key, dequeue_end_ns=dq.b, rt_start_ns=rt.a,
                      hw_start_ns=q.a, hw_end_ns=q.b, sync_start_ns=s.a,
                      sync_end_ns=s.b, hw_minus_return_ns=q.b-s.b,
                      d2h_end_ns="", hw_minus_d2h_ns="")
        if op in ("GtScalar", "LtScalar"):
            scalar, = [v for v in e.idx["cpu"].inside(s.a, s.b) if v.tid == s.tid
                       and v.name == "aten::_local_scalar_dense" and v.a <= s.a <= s.b <= v.b]
            copy, = [v for v in e.idx["cann"].inside(s.b, scalar.b)
                     if v.tid == s.tid and v.name == "AscendCL@aclrtMemcpy"]
            assert s.b <= copy.a < copy.b <= scalar.b
            record.update(d2h_end_ns=copy.b, hw_minus_d2h_ns=q.b-copy.b)
        out["sync"].append(record)
        bounds.append((q.b, q.b-s.b))
    return bounds



def split(e, flows, a, b):
    q = e.idx["hw"].next_at(b)
    api = e.by_conn.get(q.key) if q and q.a == b else None
    if not api or flows.get((q.a,q.tid)) != (api.a,api.tid):
        return q, None, None, None, None, {}
    ds = [v for v in e.idx["dequeue"].inside(api.a,api.a+1) if v.tid == api.tid]
    dq = ds[0] if len(ds) == 1 else None
    eq = e.enq.get(dq.key) if dq else None
    pieces = dict(call=(api.a,api.b))
    aten = None
    if eq:
        assert eq.a <= min(eq.b,dq.a) <= dq.a <= api.a
        pieces.update(enqueue=(eq.a,min(eq.b,dq.a)), queue=(min(eq.b,dq.a),dq.a),
                      service=(dq.a,api.a))
        stack = [v for v in e.idx["cpu"].inside(eq.a,eq.a+1) if v.tid == eq.tid
                 and v.name.startswith("aten::")]
        if stack:
            aten = max(stack,key=lambda v:(v.a,-v.b))
            pieces["aten"] = (aten.a,eq.a)
    return q, api, dq, eq, aten, pieces


def before(a,b,t):
    return min(max(0,t-a),b-a)


def add_queries(tag, out, w, query, groups, gt):
    """Use a distinct host-side census, retaining all query threads."""
    qstep = sorted(query.inside(w.a,w.b))
    calls = [x.b-x.a for x in qstep]
    row = g.stats(calls)
    inside = [v for v in groups if w.a <= v.a < w.b]
    row.update(inside_empty=sum(len(groups[v]) for v in inside), empties=len(inside),
               count_gt=len(groups[gt]), gt_empty_ns=gt.b-gt.a,
               gt_query_ns=sum(r.b-r.a for r in groups[gt]),
               gt_span_ns=groups[gt][-1].b-groups[gt][0].a,
               gt_begin_ns=groups[gt][0].a, gt_end_ns=groups[gt][-1].b)
    out["queries"].append(dict(**tag, **row))


def analyze(study,run,dev,raw,out):
    uid = dict(study=study,run=run,device=dev)
    data = {int(r["Step"])+1:r for r in csvrows(raw["step_trace_time.csv"])}
    rows,flows = g.parse(json.loads(raw["trace_view.json"]))
    assert sorted(data) == [w.key for w in sorted(rows["steps"])] == [4,5,6]
    e = g.Explain(rows,flows)
    assert len(e.by_conn) == sum(v.key is not None for v in rows["cann"])
    assert len(e.enq) == len(rows["enqueue"]) == len(rows["dequeue"])
    assert set(e.enq) == {v.key for v in rows["dequeue"]}
    links, upper = launches(e,flows)
    lower = []
    inps = {w.key:next(x for x in rows["markers"] if x.name=="jagged_input_and_h2d"
                        and w.a <= x.a < x.b <= w.b) for w in sorted(rows["steps"])}
    for w in sorted(rows["steps"]):
        lower.extend(syncs(e,w,inps[w.key],links,dict(**uid,step=w.key),out))
    clocks = [Clock(lower,upper,r) for r in RATES]
    for clock in clocks:
        assert clock.slack >= 0, (uid,clock.rate,clock.slack)
        out["clocks"].append(dict(**uid,ppm=clock.rate,sync_anchors=len(lower),
            launch_anchors=len(upper), negative_launches=sum(v<0 for t,v in upper),
            min_hw_start_minus_runtime_ns=min(v for t,v in upper),
            max_hw_end_minus_sync_ns=max(v for t,v in lower),
            min_sync_slack_ns=clock.slack))
    free,hw,comm = (g.merged(rows[k]) for k in ("free","hw","comm"))
    full = list(g.minus(list(g.minus(free,hw)),comm))
    inputs = g.merged(inps.values())
    assert len(inputs) == 3
    query = g.Index(v for v in rows["cann"] if v.name == QUERY)
    workspace = g.Index(v for v in rows["cann"] if v.name.endswith("GetWorkspaceSize"))
    groups = defaultdict(list)
    for r in query.rows:
        stack = [v for v in e.idx["cpu"].inside(r.a,r.b)
                 if v.tid==r.tid and v.name=="empty_tensor" and v.a <= r.a < r.b <= v.b]
        assert len(stack) <= 1
        if stack:
            groups[stack[0]].append(r)
    for w in sorted(rows["steps"]):
        tag = dict(**uid,step=w.key)
        line = data[w.key]
        assert int(line["Device_id"]) == dev
        start = w.a+g.ns(line["Preparing"])
        stop = start+g.ns(line["Stage"])
        part = d.clip(free,start,stop)
        delta = g.length(part)-g.ns(line["Free"])
        assert abs(delta)<=1000
        idle = list(g.minus(d.clip(full,start,stop),inputs))
        gt_ops = [x for x in e.idx["cpu"].inside(w.a,w.b)
                  if x.name=="aten::gt" and x.tid==w.tid]
        gt, = [v for v in groups if any(r.a<=v.a<v.b<=r.b and r.tid==v.tid for r in gt_ops)
               and len(groups[v])>=10]
        add_queries(tag,out,w,query,groups,gt)
        ref = groups[gt]
        totals = {r:Counter() for r in RATES}
        late = 0
        for a,b in idle:
            q,api,dq,eq,aten,pieces = split(e,flows,a,b)
            ln = b-a
            if not api:
                for x in totals.values():
                    x.update(missing=ln,unlinked=1)
                continue
            if not eq:
                for x in totals.values():
                    x.update(no_queue_link=ln)
            if eq and eq.name == "Enqueue@aclnnGtScalar" and eq.a>=gt.b and eq.a-gt.b < 250_000:
                late += 1
            record = dict(**tag,start_ns=a,end_ns=b,duration_ns=ln,task=q.name,stream=q.tid,
                connection=q.key, api=api.name,api_start_ns=api.a,api_end_ns=api.b,
                cid=eq.key if eq else "",producer_tid=eq.tid if eq else "",
                enqueue=eq.name if eq else "",enqueue_start_ns=eq.a if eq else "",
                aten=aten.name if aten else "", aten_start_ns=aten.a if aten else "")
            for clock in clocks:
                r = clock.rate
                x = totals[r]
                lo,hi = clock.window(a,b)
                row = dict(offset_lower=lo, offset_upper=hi,
                           raw_pre=before(a,b,api.b),
                           pre_lo=before(a,b,api.b+lo),pre_hi=before(a,b,api.b+hi))
                if eq:
                    row.update(prod_lo=before(a,b,eq.a+lo),prod_hi=before(a,b,eq.a+hi),
                               raw_prod=before(a,b,eq.a))
                if aten:
                    row.update(before_aten_lo=before(a,b,aten.a+lo),
                               before_aten_hi=before(a,b,aten.a+hi))
                for label,(p1,p2) in pieces.items():
                    dur = limits(a,b,p1,p2,lo,hi,r)
                    row[label+"_lo"],row[label+"_hi"] = dur
                if max(a,gt.a+lo)<min(b,gt.b+hi):
                    for label,p1,p2 in (("empty_gt",gt.a,gt.b),("sweep",ref[0].a,ref[-1].b)):
                        row[label+"_lo"],row[label+"_hi"] = limits(a,b,p1,p2,lo,hi,r)
                for label,idx in (("query",query),("workspace",workspace)):
                    if not eq:
                        continue
                    hits = [v for v in idx.inside(a-hi,b-lo) if v.tid == eq.tid and v.b <= eq.a]
                    if hits:
                        ranges = [limits(a,b,v.a,v.b,lo,hi,r) for v in hits]
                        row[label+"_lo"] = sum(t[0] for t in ranges)
                        row[label+"_hi"] = min(sum(t[1] for t in ranges),row["prod_hi"])
                        if len(hits)>0 and r==PRIMARY and label=="workspace" and row[label+"_hi"]>=100_000:
                            for v in hits:
                                out["workspace"].append(dict(**tag,start_ns=a,end_ns=b,task=q.name,
                                    cid=eq.key,tid=v.tid,api=v.name,api_start_ns=v.a,api_end_ns=v.b,
                                    **dict(zip(("overlap_lo_ns","overlap_hi_ns"),
                                               limits(a,b,v.a,v.b,lo,hi,r)))))
                row.update(post_lo=ln-row["pre_hi"],post_hi=ln-row["pre_lo"],
                           raw_post=ln-row["raw_pre"])
                if r==PRIMARY and (ln>=100_000 or row.get("sweep_hi",0)):
                    record.update({label+"_ns":row.get(label,0) for label in FIELDS+("offset_lower","offset_upper")})
                    out["tails"].append(record)
                x.update(row)
        out["queries"][-1]["gt_endpoints"] = late
        for r,x in totals.items():
            assert x["missing"]+x["pre_lo"]+x["post_hi"]==g.length(idle)
            assert x["missing"]+x["pre_hi"]+x["post_lo"]==g.length(idle)
            assert x["missing"]+x["raw_pre"]+x["raw_post"]==g.length(idle)
            for k,length in [("sweep",ref[-1].b-ref[0].a),("empty_gt",gt.b-gt.a)]:
                x[k+"_hi"] = min(x[k+"_hi"],ceildiv(length*SCALE,SCALE-r))
            for k in FIELDS:
                if k.endswith("_lo"):
                    assert 0<=x[k]<=x[k[:-2]+"hi"],(tag,k)
            out["steps"].append(dict(**tag,ppm=r,free_ns=g.length(part),free_diff_ns=delta,
                stage_ns=stop-start,idle_ns=g.length(idle),gaps=len(idle),unlinked=x["unlinked"],
                missing_ns=x["missing"],no_queue_link_ns=x["no_queue_link"],
                **{k+"_ns":x[k] for k in FIELDS}))


FIELDS = ("raw_pre","raw_prod","raw_post") + tuple(k+"_"+s
    for k in ("pre","post","prod","before_aten","aten","enqueue","queue","service","call",
              "query","workspace","empty_gt","sweep") for s in ("lo","hi"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    out = defaultdict(list)
    for study,pins in [("private",PINS),("scratch",HELD)]:
        for run,dev,raw,_ in sources(pins,defaultdict(list)):
            print(study,run,dev,flush=True)
            analyze(study,run,dev,raw,out)
    assert len(out["steps"]) == 36*len(RATES)
    assert len(out["sync"]) == 36*len(ANCHOR)
    digests = []
    for key,rows in out.items():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        blob = stream.getvalue().encode("utf-8")
        digests.append(f"{sha256(blob).hexdigest()}  {key}.csv\n")
        path = HERE / (key+".csv")
        if args.check:
            assert path.read_bytes() == blob,path
        else:
            with path.open("xb") as fd:
                fd.write(blob)
    lock = HERE / "results.sha256"
    blob = "".join(digests).encode("ascii")
    if args.check:
        assert lock.read_bytes() == blob,lock
    else:
        with lock.open("xb") as fd:
            fd.write(blob)
    print("verified" if args.check else "wrote",len(digests),"tables")


if __name__=="__main__":
    main()
