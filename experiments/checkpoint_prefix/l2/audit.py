"""Inspect physical streams, raw ATen nesting and per-step delays."""
from bisect import bisect_left
from collections import defaultdict
from math import ceil
from statistics import mean, median
import ingest

record, wait = "EVENT_RECORD", "EVENT_WAIT"



def aten_signature(t, tag, out):
    # A Python dispatch callback can wrap one physical ATen call with another
    # same-name CPU scope. Keep all distinct outer calls, including views and
    # calls with no queue work. Attribute the wrapped slots diagnostically.
    by_tid, stacks = defaultdict(list), defaultdict(list)
    for q in t.non_event:
        by_tid[q.sid].append(q.a)
    for times in by_tid.values():
        times.sort()
    signature, nonempty = [], []
    t.producer_scope = {}
    by_time = {(q.sid, q.a): q.key for q in t.non_event}
    ingest.require(len(by_time)==len(t.non_event), "ambiguous non-event enqueue start")
    nested = same_work = 0
    for x in sorted(t.b["aten"], key=lambda v: (v.a, -v.b)):
        stack = stacks[x.sid]
        while stack and stack[-1][0].b <= x.a:
            stack.pop()
        times = by_tid[x.sid]
        before, after = bisect_left(times, x.a), bisect_left(times, x.b)
        parent = next((s for s in reversed(stack) if s[0].n == x.n and x.b <= s[0].b), None)
        if parent is None:
            signature.append((x.n, before, after))
            if before < after:
                nonempty.append(signature[-1])
        else:
            nested += 1
            same_work += int(parent[1:] == (before, after))
        for a in times[before:after]:
            key = by_time[x.sid,a]
            if t.eq[key].inside(x):
                scopes = t.producer_scope.setdefault(key, [x,x])
                scopes[-1] = x
        stack.append((x, before, after))
    out["aten_scopes"].append(dict(**tag,outer=len(signature),nested=nested,
        nested_same_work=same_work,nested_partial=nested-same_work,
        outer_sha=ingest.digest(signature),outer_work_sha=ingest.digest(nonempty)))
    return signature, nonempty


def distributions(t, tag, out):
    buckets = defaultdict(list)
    for q in t.queue:
        kind = q.n if q.n.endswith("_event") else "all_non_event"
        key = (t.source[q.key],kind)
        pop = t.pops[q.key]
        buckets[*key,"enqueue_us"].append(q.dt/1e3)
        buckets[*key,"signed_wait_us"].append((pop.a-q.b)/1e3)
        buckets[*key,"service_us"].append(pop.dt/1e3)
        if q.key in t.producer_scope:
            outer, inner = t.producer_scope[q.key]
            buckets[*key,"inner_prepare_us"].append((q.a-inner.a)/1e3)
            buckets[*key,"outer_prepare_us"].append((q.a-outer.a)/1e3)
    for api in t.b["api"]:
        step = t.source[t.parents[api.key]]
        buckets[step,api.n,"api_us"].append(api.dt/1e3)
    for (step,kind,field),values in sorted(buckets.items()):
        values.sort()
        n = len(values)
        out["step_latency"].append(dict(**tag,step=step,kind=kind,metric=field,n=n,
            mean=mean(values),minimum=values[0],p50=median(values),
            p95=values[ceil(.95*n)-1],p99=values[ceil(.99*n)-1],maximum=values[-1]))


def stream_windows(t, tag, out, seq):
    seq["aten_outer"], seq["aten_work"] = aten_signature(t, tag, out)
    distributions(t,tag,out)
    seq["stream_work"] = []
    seq["stream_all"] = []
    for step in ingest.STEPS:
        lanes = defaultdict(list)
        for x in t.by_step[step]:
            lanes[x.sid].append(x)
        for sid, spans in sorted(lanes.items()):
            work = [x for x in spans if x.n not in ingest.EVENT]
            signature = ingest.digest([(t.ordinal[t.parents[x.key]],t.hw[x]) for x in work])
            seq["stream_work"].append((step,sid,len(work),signature))
            full = ingest.digest([(t.ordinal[t.parents[x.key]],t.hw[x]) for x in spans])
            seq["stream_all"].append((step,sid,len(spans),full))
            def bounds(items):
                if not items:
                    return "", "", ""
                start, end = min(x.a for x in items),max(x.b for x in items)
                return start,end,(end-start)/1e6
            a,b,c = bounds(spans)
            d,e,f = bounds(work)
            out["stream_windows"].append(dict(**tag,step=step,stream=sid,physical=len(spans),all_sha=full,
                records=sum(x.n==record for x in spans),waits=sum(x.n==wait for x in spans),
                first_ns=a,last_ns=b,span_ms=c,non_event=len(work),non_event_sha=signature,
                work_first_ns=d,work_last_ns=e,work_span_ms=f,work_union_ms=ingest.union(work)/1e6))
