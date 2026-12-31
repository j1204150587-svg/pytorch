"""Require unchanged event slots and actual submitted tasks on every stream."""
from bisect import bisect_left
from collections import defaultdict
from math import ceil
from statistics import mean, median
import base, ingest, review, windows

mark = windows.mark
main = ingest.MAIN
record, wait = "EVENT_RECORD", "EVENT_WAIT"
original_submissions = review.submissions
original_process = base.process


def aten_signature(t, tag, out):
    # A Python dispatch callback can wrap one physical ATen call with another
    # same-name CPU scope. Keep all distinct outer calls, including views and
    # calls with no queue work. Attribute the wrapped slots diagnostically.
    by_tid, stacks = defaultdict(list), defaultdict(list)
    for q in t.non_event:
        by_tid[q.sid].append(q.a)
    for times in by_tid.values():
        times.sort()
    signature = []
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
        else:
            nested += 1
            same_work += int(parent[1:] == (before, after))
        stack.append((x, before, after))
    out["aten_scopes"].append(dict(**tag,outer=len(signature),nested=nested,
        nested_same_work=same_work,nested_partial=nested-same_work,
        outer_sha=ingest.digest(signature)))
    return signature


def distributions(t, tag, out):
    buckets = defaultdict(list)
    for q in t.queue:
        kind = q.n if q.n.endswith("_event") else "all_non_event"
        key = (t.source[q.key],kind)
        pop = t.pops[q.key]
        buckets[*key,"enqueue_us"].append(q.dt/1e3)
        buckets[*key,"signed_wait_us"].append((pop.a-q.b)/1e3)
        buckets[*key,"service_us"].append(pop.dt/1e3)
    for api in t.b["api"]:
        step = t.source[t.parents[api.key]]
        buckets[step,api.n,"api_us"].append(api.dt/1e3)
    for (step,kind,field),values in sorted(buckets.items()):
        values.sort()
        n = len(values)
        out["step_latency"].append(dict(**tag,step=step,kind=kind,metric=field,n=n,
            mean=mean(values),minimum=values[0],p50=median(values),
            p95=values[ceil(.95*n)-1],p99=values[ceil(.99*n)-1],maximum=values[-1]))


def stream_windows(t, tag, out):
    row, seq = original_submissions(t,tag,out)
    seq["aten_outer"] = aten_signature(t, tag, out)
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
    return row,seq


def expected(k):
    # Non-event ordinals are zero based, and point to the *next* enqueue.
    aux = k["primary"]["stream"]
    return {
        (k["sort"]["slot"]+1,record,main):"sort_record",
        (k["div"]["slot"]+1,record,main):"div_record",
        (k["cast"]["slot"]+1,record,main):"cast_record",
        (k["range"]["slot"],wait,aux):"inverse_input_wait",
    }


def event_checks(run,device,seq,out):
    tag = dict(run=run,device=device)
    links,events = defaultdict(dict),defaultdict(list)
    for x in base.select(out["links"],run,device):
        links[x["step"],x["frame"]][x["role"]] = x
    for x in base.select(out["events"],run,device):
        events[x["step"],x["frame"]].append(x)
    for (step,j),k in sorted(links.items()):
        part = dict(**tag,step=step,frame=j)
        targets = expected(k)
        found = []
        retained = {}
        for x in events[step,j]:
            addr = x["slot"],x["name"],x["stream"]
            if addr in targets:
                name = targets[addr]
                found.append(name)
                x["role"] = name
            elif x["role"]!="other":
                retained[x["role"]] = x
        mark(out,part,"original S event slots present",found,list(targets.values()))
        roles = ["input_record","input_wait","join1_record","join1","join2_record","join2"]
        if not mark(out,part,"retained edges in queue order",list(retained),roles):
            continue
        # The earlier handoff also precedes the inverse. Keep both side waits.
        ir,iw = retained["input_record"],retained["input_wait"]
        ok = (k["sort"]["end_ns"]<=ir["start_ns"]+1 and
              ir["end_ns"]<=iw["end_ns"]+1 and iw["end_ns"]<=k["linear"]["start_ns"]+1 and
              k["primary"]["end_ns"]<=k["range"]["start_ns"]+1 and
              iw["stream"]==k["linear"]["stream"]==k["range"]["stream"]==k["inverse"]["stream"])
        mark(out,part,"retained input wait covers inverse",ok,True)
        out["coverage"].append(dict(**part,input_record=ir["cid"],input_wait=iw["cid"],
            join1=retained["join1"]["cid"],join2=retained["join2"]["cid"],
            sort_to_record_us=(ir["start_ns"]-k["sort"]["end_ns"])/1e3,
            input_wait_to_inverse_us=(k["inverse"]["start_ns"]-iw["end_ns"])/1e3,
            covered=ok,expected_slots=ingest.packed(list(targets)),observed=ingest.packed(found)))
def process(run,device,data,refs,out):
    seq = original_process(run,device,data,refs,out)
    event_checks(run,device,seq,out)
    return seq


def per_step(left,right,order,d,out):
    def rows(table,r,fields):
        return {tuple(x[k] for k in fields):x for x in base.select(out[table],r,d)}
    tag = dict(run=left+"/"+right,device=d)
    a,b = [rows("counts",r,("step",)) for r in (left,right)]
    u,v = [rows("stream_windows",r,("step","stream")) for r in (left,right)]
    mark(out,tag,"physical stream set",sorted(v),sorted(u))
    for step in ingest.STEPS:
        part = dict(**tag,step=step)
        x,y = a[step,],b[step,]
        expected_delta = dict(non_event=0,record_api=0,wait_api=0,event_record=0,
            event_wait=0,waits_without_visible_task=0,hostargs=0,handle=0,copies=0,nodes=0,
            physical_without_profile=0,physical_without_events_or_profile=0)
        delta = {k:y[k]-x[k] for k in (*expected_delta,"enqueue","destroy")}
        for k,want in expected_delta.items():
            mark(out,part,k+" delta",delta[k],want)
        mark(out,part,"enqueue delta fully accounted by destroy",delta["enqueue"],delta["destroy"])
        for idx in sorted(u.keys()&v.keys()):
            if idx[0]!=step:
                continue
            sid = idx[1]
            changes = [v[idx][k]-u[idx][k] for k in ("records","waits","non_event")]
            mark(out,part,f"stream {sid} records/waits/non-events",changes,
                 [0,0,0])
        out["event_changes"].append(dict(order=order,control=left,candidate=right,
            device=d,step=step,**{k+"_delta":val for k,val in delta.items()}))


review.submissions = stream_windows
base.process = process
base.SAME += ("aten_outer",)
