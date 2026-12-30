"""Offline Q67 Level2 comparison of two writes following a collective."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import mean
import sys
import tarfile
from typing import NamedTuple


READER = "12c238c6fd59006a7e71d492990eaeda69796ef86ed3c83800ecac1466adbd02"
INPUTS = ("kernel_details.csv", "trace_view.json")
RANKS = ("rank000", "rank001")
STEPS = (4, 5, 6)
LAUNCH = ("AscendCL@aclrtLaunchKernelWithHostArgs", "Runtime@KernelLaunchWithHandle",
          "AscendCL@aclrtMemcpyAsync")
EVENT_API = ("AscendCL@aclrtRecordEvent", "AscendCL@aclrtStreamWaitEvent")
FINGERPRINT = ("Name", "Type", "Accelerator Core", "Block Num", "Mix Block Num",
               "Input Shapes", "Input Data Types", "Input Formats", "Output Shapes",
               "Output Data Types", "Output Formats")
WRITE = "aclnnInplaceZero_ZerosLikeAiCore_ZerosLike"
AG = "Enqueue@HcclAllGather"
SYNC = "AscendCL@aclrtSynchronizeDeviceWithTimeout"


def check(ok, *msg):
    if not ok:
        raise ValueError(msg)


def one(xs, *msg):
    xs = list(xs)
    check(len(xs)==1, "expected one", len(xs), *msg)
    return xs[0]


def ns(t):
    return round(Decimal(t)*1000)


def dump(value):
    return json.dumps(value, separators=(",",":"), sort_keys=True, allow_nan=False)


def signature(value):
    return sha256(dump(value).encode()).hexdigest()


def save(path, rows):
    check(rows, path)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Span(NamedTuple):
    a: int
    b: int
    tid: int
    name: str
    conn: int
    task: int = -1

    def inside(self, parent):
        return self.tid==parent.tid and parent.a<=self.a and self.b<=parent.b+1

    @property
    def ms(self):
        return (self.b-self.a)/1e6


def union_ms(spans):
    end = total = 0
    for x in sorted(spans):
        total += max(0, x.b-max(x.a,end))
        end = max(end,x.b)
    return total/1e6


def intersect(x,y):
    return max(0,min(x.b,y.b)-max(x.a,y.a))/1e6


def files(root, archive, runs):
    expected = {(n,r,f) for n in runs for r in RANKS for f in INPUTS}
    manifest = root/"traces.sha256"
    hashes = {}
    if manifest.exists():
        for line in manifest.read_text(encoding="utf8").splitlines():
            h,p = line.split("  ",1)
            p = p.removeprefix("./")
            check(p not in hashes,"duplicate manifest path",p)
            hashes[p]=h
        check(hashes,"empty traces.sha256")

    def item(path,raw):
        parts=path.split("/")
        key=(parts[0],parts[1],parts[-1])
        check(key in expected, "duplicate input", path)
        expected.remove(key)
        h=sha256(raw).hexdigest()
        check(not hashes or hashes.get(path)==h,"unverified input",path)
        return key,raw,dict(file=path,sha256=h,manifest=bool(hashes))

    if archive:
        with tarfile.open(archive,"r:gz") as tf:
            for f in tf:
                path=f.name.removeprefix("./")
                parts=path.split("/")
                if len(parts)>2 and parts[0] in runs and parts[1] in RANKS and parts[-1] in INPUTS:
                    check(f.isfile(),path)
                    yield item(path,tf.extractfile(f).read())
    else:
        for run,rank,name in sorted(expected):
            path=one((root/run/rank).rglob(name),run,rank,name)
            yield item(path.relative_to(root).as_posix(),path.read_bytes())
    check(not expected,"missing inputs",sorted(expected))


def details(raw,device):
    out=defaultdict(list)
    for r in csv.DictReader(io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig")):
        if r["Name"].startswith("hcom_"):
            continue
        check(int(r["Device_id"])==device,"device",device,r["Device_id"])
        key=ns(r["Start Time(us)"]),int(r["Stream ID"]),int(r["Task ID"])
        out[int(r["Step Id"])+1].append((key,ns(r["Duration(us)"]),tuple(r[k] for k in FINGERPRINT)))
    check(sorted(out)==list(STEPS),"missing profiler step")
    return out


def trace(raw,events):
    queue,aten,comm,acl,host,sync,zeros,hardware,events_on_device=[],[],[],[],[],[],[],{},[]
    dequeue,launch,event_api={}, {}, {}
    windows,ids=[],{}
    hardware_pids,comm_pids=set(),set()
    for x in events(io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig")):
        name=x.get("name","")
        if name=="process_name":
            ids[x["args"]["name"]]=x["pid"]
        if x.get("ph")!="X":
            continue
        args=x.get("args",{})
        cat=x.get("cat")
        kind=args.get("Task Type","")
        if not (kind or cat in ("enqueue","dequeue") or name in LAUNCH+EVENT_API or
                name in (SYNC,"c10d::_allgather_base_","Node@launch")
                or name.startswith(("aten::","hcom_","ProfilerStep#"))):
            continue
        a=ns(x["ts"])
        span=Span(a,a+ns(x["dur"]),int(x["tid"]),name,
                  int(args.get("correlation_id",args.get("connection_id",-1))),
                  int(args.get("Task Id",-1)))
        if cat=="enqueue":
            queue.append(span)
        elif cat=="dequeue":
            check(span.conn not in dequeue,"duplicate dequeue",span)
            dequeue[span.conn]=span
        elif kind.startswith(("AI_","MIX_","KERNEL")):
            hardware_pids.add(x["pid"])
            key=(a,span.tid,span.task)
            check(key not in hardware,"duplicate kernel",span)
            hardware[key]=span
        elif name in ("EVENT_RECORD","EVENT_WAIT") and kind:
            hardware_pids.add(x["pid"])
            events_on_device.append(span)
        elif name in LAUNCH:
            acl.append(span)
        elif name in EVENT_API:
            event_api[span.conn]=span
        elif name=="Node@launch" and args["item_id"].startswith(("hcom_allGather", "aclnnInplaceZero")):
            check(span.conn not in launch,"duplicate launch id",span)
            launch[span.conn]=span
        elif name.startswith("aten::") and cat=="cpu_op":
            aten.append(span)
            if name=="aten::zero_":
                zeros.append(span)
        elif name.startswith("hcom_"):
            comm_pids.add(x["pid"])
            comm.append((span,(name.split("__")[0],args["data_type"],args["count"],
                               args["rank_size"],args["alg_type"])))
        elif name=="c10d::_allgather_base_":
            host.append(span)
        elif name==SYNC:
            sync.append(span)
        elif name.startswith("ProfilerStep#"):
            windows.append(int(name[13:])+1)
    check(hardware_pids=={ids["Ascend Hardware"]} and comm_pids=={ids["Communication"]},
          "unexpected device or HCCL process")
    check(sorted(windows)==list(STEPS) and len(comm)==19 and len(host)==3,"window or HCCL count")
    check(all(c[3:]==(2,"RING-RING-NHR") for _,c in comm),"HCCL algorithm or size")
    queue.sort(key=lambda x:x.conn)
    check(len(queue)==len(set(x.conn for x in queue)), "duplicate enqueue")
    for seq in (acl,aten,comm,sync,host,events_on_device):
        seq.sort(key=(lambda x:x[0].a) if seq is comm else (lambda x:x.a))
    return dict(queue=queue,aten=aten,acl=acl,comm=comm,hardware=hardware,host=host,sync=sync,
                events=events_on_device,event_api=event_api,launch=launch,dequeue=dequeue,zeros=zeros)


def acl_link(t,task,q,tag):
    pop=t["dequeue"][q.conn]
    link=t["launch"][task.conn]
    check(pop.name==q.name.replace("Enqueue@","Dequeue@") and link.inside(pop),
          "launch outside dequeue",tag,q,pop,task)
    return pop


def events_in(t,begin,end,streams,tag):
    # Event records and waits have separate connection IDs. Map each event to
    # its launch; the trace provides no shared event-handle identity.
    data=[]
    for dev in t["events"]:
        # A previously idle private stream may enter its wait long before
        # the producing stream reaches the cast. Anchor it by the wait end.
        if dev.tid not in streams or not (begin<=dev.b<=end+1 and dev.a<end):
            continue
        api=t["event_api"][dev.conn]
        check(api.name==EVENT_API[int(dev.name=="EVENT_WAIT")],"device / ACL event type",tag,dev)
        pop=one((d for d in t["dequeue"].values() if api.inside(d)),tag,"event dequeue",dev)
        q=t["by_id"][pop.conn]
        check(q.name==("Enqueue@wait_event" if dev.name=="EVENT_WAIT" else "Enqueue@record_event"),
              "event queue type",tag,q)
        data.append((dev,q,api))
    return data


def aten_diagnostics(t):
    # Retain raw ATen as a hard check. Also show a secondary view of nested
    # Python mode forwarding, without treating similar names as proof.
    queues=defaultdict(list)
    for q in t["queue"]:
        if not q.name.endswith("_event"):
            queues[q.tid].append(q.a)
    for stamps in queues.values():
        stamps.sort()

    def calls(x):
        stamps=queues[x.tid]
        return bisect_left(stamps,x.a),bisect_left(stamps,x.b)

    stack=defaultdict(list)
    children=defaultdict(list)
    rows=t["aten"]
    for j,x in enumerate(rows):
        s=stack[x.tid]
        while s and (rows[s[-1]].b<=x.a or not x.inside(rows[s[-1]])):
            s.pop()
        if s:
            children[s[-1]].append(j)
        s.append(j)
    folded,bookkeeping=set(),set()
    for j,ids in children.items():
        x=rows[j]
        same=[i for i in ids if rows[i].name==x.name]
        if len(same)!=1:
            continue
        i=same[0]
        other=[k for k in ids if k!=i]
        if x.a==rows[i].a and x.b==rows[i].b:
            continue
        if calls(x)!=calls(rows[i]):
            continue
        if all(rows[k].name=="aten::record_stream" and not children.get(k)
               and calls(rows[k])[0]==calls(rows[k])[1] for k in other):
            folded.add(i)
            bookkeeping.update(other)
    omit=folded|bookkeeping
    return [x.name for i,x in enumerate(rows) if i not in omit],Counter(
        rows[i].name for i in folded),len(bookkeeping)


def window(t,tag,group,meta,ag,ag_q,scope,baseline):
    # Explicit offline landmarks. No production dispatch uses these signatures.
    run,device,step=tag.values()
    primary=47
    main=[x for x in group if x.tid==primary]
    i=one((j for j,x in enumerate(main) if x.name=="ApplyAdamW1"),tag,"Adam")
    cast=main[i+1]
    check(cast.name.endswith("_CastAiCore_Cast") and cast.b<=ag.a+1,tag,"predecessor")
    k=i+2
    stage=main[k] if device==7 else None
    if stage:
        check(stage.name=="aclnnInplaceCopy_TensorMoveAiCore_TensorMove"
              and meta[stage][5]==meta[stage][8]=='"1504745640"'
              and meta[stage][6]==meta[stage][9]=="DT_BF16"
              and cast.b<=stage.a+1 and stage.b<=ag.a+1,tag,"wrong staging copy")
        k+=1
    writes=[x for x in group if x.name==WRITE and meta[x][8]=='"3009491280"']
    check(len(writes)==2 and all(meta[x][5]==meta[x][8] and meta[x][6]==meta[x][9]=="FLOAT"
          and meta[x][7]==meta[x][10]=="ND" for x in writes),tag,"write signature")
    first,last=writes
    check(first.tid==last.tid and first.b<=last.a+1,tag,"writes not serialized")
    side=first.tid
    moved=side!=primary
    check(baseline== (not moved),tag,"wrong arm for writes",side)
    if baseline:
        check(main[k:k+2]==writes and first.a>=ag.b-1,tag,"baseline order")
    else:
        check([x for x in group if x.tid==side]==writes,tag,"write stream is not private")
    after=main[k+(0 if moved else 2)]
    check(after.a>=max(last.b,ag.b)-1,tag,"main stream resumed early")
    check(ag_q.inside(scope),tag,"c10d nesting")
    ag_pop=acl_link(t,ag,ag_q,tag)
    idx=t["positions"][ag_q.conn]
    if stage:
        prev=next(x for x in reversed(t["queue"][:idx]) if not x.name.endswith("_event"))
        check(prev.name=="Enqueue@aclnnInplaceCopy" and prev.inside(scope),tag,"staging enqueue")
    following=[x for x in t["queue"][idx+1:] if not x.name.endswith("_event")]
    qs=following[:2]
    check(len(qs)==2 and all(x.name=="Enqueue@aclnnInplaceZero" and x.tid==ag_q.tid for x in qs),
          tag,"unexpected task after AllGather")
    pops=[]
    for task,q in zip(writes,qs):
        check(any(q.inside(h) and h.a>=scope.b for h in t["zeros"]),tag,"write outside aten::zero_")
        pops.append(acl_link(t,task,q,tag))
    check(ag_pop.b<=pops[0].a and pops[0].b<=pops[1].a,tag,"dequeue order")
    sync=next(x for x in t["sync"] if x.tid==ag_q.tid and x.a>=qs[1].b)
    check(len(following)>2 and sync.a<=following[2].a,tag,"missing original device synchronization")
    links=events_in(t,cast.b-1,after.a,{primary,side},tag)
    origin_waits=[(x,q) for x,q,_ in links if x.tid==primary and x.name=="EVENT_WAIT"]
    origin_record=[(x,q) for x,q,_ in links if x.tid==primary and x.name=="EVENT_RECORD"]
    comm_wait,comm_wait_q=one(((x,q) for x,q in origin_waits if ag_q.conn<q.conn<qs[0].conn
                               and x.b>=ag.b-1),tag,"HCCL wait")
    check(comm_wait.a<=ag.b and comm_wait.b>=ag.b-1,tag,"HCCL completion not waited for")
    check(len(origin_waits)==(3 if moved else 1),tag,"unexpected main wait count",origin_waits)
    joins=[]
    if moved:
        before=[(x,q) for x,q,_ in links if x.tid==side and x.name=="EVENT_WAIT"
                and x.b<=first.a+1 and q.conn<qs[0].conn]
        pre,preq=one(before,tag,"no unique write-stream wait")
        check(any(r.b<=pre.b+1 and rq.conn<preq.conn for r,rq in origin_record),
              tag,"missing main readiness record")
        for m,(write,q) in enumerate(zip(writes,qs)):
            limit=qs[1].conn if not m else following[2].conn
            record,rq=one(((r,a) for r,a,_ in links if r.tid==side and r.name=="EVENT_RECORD"
                           and q.conn<a.conn<limit),tag,m,"missing side completion record")
            wait,wq=one(((r,a) for r,a in origin_waits if rq.conn<a.conn<limit),tag,m,"main join")
            check(write.b<=record.a+1 and record.b<=wait.b+1 and wait.b<=after.a+1
                  and wq.a<=sync.a and comm_wait.b<=wait.a+1,tag,m,"join order")
            joins.append(wait)
    completion=max(last.b,ag.b)
    fenced=max([completion,comm_wait.b]+[r.b for r in joins])
    ov=[intersect(x,ag) for x in writes]
    overlap=sum(ov)
    lead=(ag.a-pops[-1].b)/1e6
    row=dict(**tag,kernels=len(group),kernel_union_ms=union_ms(group),
             main=primary,write_stream=side,moved=moved,
             cast_end_ns=cast.b,pre_ag_ms=(ag.a-cast.b)/1e6,stage_ms=stage.ms if stage else 0,
             ag_ns=ag.a,ag_conn=ag.conn,ag_ms=ag.ms,ag_queue=ag_q.conn,
             comm_wait_ns=comm_wait.a,comm_wait_ms=comm_wait.ms,comm_wait_queue=comm_wait_q.conn,
             writes_ms=first.ms+last.ms,w1_ns=first.a,w1_ms=first.ms,w1_task=first.task,
             w1_conn=first.conn,w1_queue=qs[0].conn,w2_ns=last.a,w2_ms=last.ms,w2_task=last.task,
             w2_conn=last.conn,w2_queue=qs[1].conn,lead_ms=lead,
             w1_overlap_ms=ov[0],w2_overlap_ms=ov[1],overlap_ms=overlap,
             overlap_pct=100*overlap/(first.ms+last.ms),
             write_tail_ms=max(0,last.b-ag.b)/1e6,main_joins=len(joins),
             join1_ns=joins[0].a if joins else "",join2_ns=joins[1].a if joins else "",
             join_ms=sum(x.ms for x in joins),main_resume_ns=after.a,
             start_to_completion_ms=(completion-cast.b)/1e6,
             start_to_fenced_ms=(fenced-cast.b)/1e6,
             sync_ns=sync.a,sync_ms=sync.ms)
    evrows=[dict(**tag,stream=d.tid,task=d.task,name=d.name,queue=q.conn,connection=d.conn,
                 enqueue_ns=q.a,acl_ns=a.a,device_ns=d.a,duration_us=(d.b-d.a)/1e3)
            for d,q,a in links]
    return row,evrows,writes,k


def analyze(run,device,data,t,baseline):
    tag=dict(run=run,device=device)
    t["positions"]={x.conn:j for j,x in enumerate(t["queue"])}
    t["by_id"]={x.conn:x for x in t["queue"]}
    agqs=[x for x in t["queue"] if x.name==AG]
    ags=[x for x,c in t["comm"] if x.name.startswith("hcom_allGather") and c[1:3]==("BFP16",1504745640)]
    check(len(agqs)==len(ags)==3,tag,"expected 3 AllGather")
    frames,streams,events=[],[],[]
    logical,without,all_streams=[],[],[]
    for step,ag,agq,scope in zip(STEPS,ags,agqs,t["host"]):
        info=dict(**tag,step=step)
        meta={}
        for key,dur,sig in data[step]:
            x=t["hardware"].pop(key)
            check(abs(x.b-x.a-dur)<=1 and x.name==sig[0],info,"kernel CSV / trace mismatch",x)
            meta[x]=sig
        group=sorted(meta)
        check(len(group)==12602+(step==4)+(device==7),info,"unexpected device count")
        row,ev,writes,slot=window(t,info,group,meta,ag,agq,scope,baseline)
        events.extend(ev)
        frames.append(row)
        raw=defaultdict(list)
        base=defaultdict(list)
        for x in group:
            raw[x.tid].append(meta[x])
            if x not in writes:
                base[x.tid].append(meta[x])
        check(len(base)==2 and 47 in base and
              sum(len(v)==2688 for s,v in base.items() if s!=47)==1,
              info,"unexpected main or replay stream")
        for sid,xs in sorted(raw.items()):
            filtered=base.get(sid,[])
            role="main" if sid==47 else "replay" if filtered else "writes"
            streams.append(dict(**info,stream=sid,role=role,kernels=len(xs),writes=len(xs)-len(filtered),
                                raw_sha=signature(xs),without_writes=len(filtered),filtered_sha=signature(filtered)))
        # Restore the two writes after the original cast and optional staging,
        # preserving the complete order of every other stream.
        replay=one((xs for s,xs in base.items() if s!=47),info,"replay")
        main=base[47]
        restored=main[:slot]+[meta[x] for x in writes]+main[slot:]
        if baseline:
            check(restored==raw[47],info,"baseline restoration")
        logical.append(signature([restored,replay]))
        without.append({sid:signature(xs) for sid,xs in base.items()})
        all_streams.append({sid:signature(xs) for sid,xs in raw.items()})
        row.update(logical_sha=logical[-1],filtered_sha=signature(without[-1]))
    check(not t["hardware"],tag,"unmatched device work")
    seq=dict(aten=[x.name for x in t["aten"]],
             non_event=[x.name for x in t["queue"] if not x.name.endswith("_event")],
             acl=[x.name for x in t["acl"]],comm=[c for _,c in t["comm"]],
             filtered=without,logical=logical)
    c=Counter(seq["acl"])
    diagnostic,wrapped,bookkeeping=aten_diagnostics(t)
    check((len(seq["non_event"]),c[LAUNCH[0]],c[LAUNCH[1]],c[LAUNCH[2]])==
          (33944+3*(device-6),37804+3*(device-6),3,2160-(device-6)),tag,"launch count",dict(c))
    summary=dict(**tag,enqueue=len(t["queue"]),aten=len(seq["aten"]),non_event=len(seq["non_event"]),
                 hostargs=c[LAUNCH[0]],handle=c[LAUNCH[1]],copies=c[LAUNCH[2]],comm=len(seq["comm"]),
                 kernels=sum(row["kernels"] for row in frames),
                 event_wait=sum(x.name=="EVENT_WAIT" for x in t["events"]),
                 event_record=sum(x.name=="EVENT_RECORD" for x in t["events"]),
                 raw_stream_sha=signature(all_streams),diagnostic_aten_sha=signature(diagnostic),
                 nested_wrappers=dump(wrapped),nested_record_stream=bookkeeping,
                 **{k+"_sha":signature(v) for k,v in seq.items()})
    return dict(frames=frames,streams=streams,events=events,summary=summary,seq=seq)


def compare(a,b,self_check):
    left,right=a["summary"],b["summary"]
    device=left["device"]
    check(device==right["device"],device)
    row=dict(control=left["run"],candidate=right["run"],device=device,self_check=self_check)
    diff=[]
    for k,u in a["seq"].items():
        v=b["seq"][k]
        row["same_"+k]=u==v
        if u!=v:
            j=next((j for j,(x,y) in enumerate(zip(u,v)) if x!=y),min(len(u),len(v)))
            diff.append(dict(device=device,sequence=k,control_count=len(u),candidate_count=len(v),
                             index=j,control=u[max(0,j-3):j+4],candidate=v[max(0,j-3):j+4]))
    row.update(same_raw_streams=left["raw_stream_sha"]==right["raw_stream_sha"],
               diagnostic_same_aten=left["diagnostic_aten_sha"]==right["diagnostic_aten_sha"],
               enqueue_delta=right["enqueue"]-left["enqueue"],
               wait_delta=right["event_wait"]-left["event_wait"],
               record_delta=right["event_record"]-left["event_record"],
               matched_sequences=not diff)
    for k in ("kernel_union_ms","pre_ag_ms","stage_ms","ag_ms","writes_ms","overlap_ms",
              "write_tail_ms","join_ms","start_to_completion_ms","start_to_fenced_ms"):
        u,v=(mean(x[k] for x in obj["frames"]) for obj in (a,b))
        row["control_"+k]=u
        row["candidate_"+k]=v
        row["saved_"+k]=u-v
    row["both_overlap_steps"]=sum(min(x["w1_overlap_ms"],x["w2_overlap_ms"])>0 for x in b["frames"])
    row["joins"]=sum(x["main_joins"] for x in b["frames"])
    if self_check:
        row["pass"]=not diff and row["same_raw_streams"] and row["joins"]==0 and row["both_overlap_steps"]==0
    else:
        row["pass"]=(not diff and row["joins"]==6 and row["both_overlap_steps"]==3
                     and row["saved_start_to_completion_ms"]>=8)
    return row,diff


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path("."))
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--runs",nargs=2,default=["db","df"],metavar=("BASELINE","CANDIDATE"))
    cli.add_argument("--self-check",action="store_true",help="Read one baseline only, --runs db db")
    cli.add_argument("--out",type=Path,default=Path("trace_check"))
    args=cli.parse_args()
    base,candidate=args.runs
    check((base==candidate)==args.self_check,"self-check requires the same baseline twice")
    check(all(s.isidentifier() for s in args.runs),args.runs)
    sys.path.insert(0,str(args.root.resolve()))
    check(sha256((args.root/"trace_stats.py").read_bytes()).hexdigest()==READER,"unexpected trace_stats.py")
    from trace_stats import events
    pending,results,inputs={},{},[]
    for (run,rank,name),raw,source in files(args.root,args.archive,set(args.runs)):
        inputs.append(source)
        device=6+RANKS.index(rank)
        pair=pending.setdefault((run,device),{})
        pair[name]=details(raw,device) if name==INPUTS[0] else trace(raw,events)
        del raw
        if len(pair)==2:
            res=analyze(run,device,pair[INPUTS[0]],pair[INPUTS[1]],run==base)
            results[run,device]=res
            print(res["summary"],flush=True)
            del pending[run,device]
            del pair
    check(not pending and len(results)==2*len(set(args.runs)), "missing traces")
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    ordered=[results[r,d] for r in dict.fromkeys(args.runs) for d in (6,7)]
    save(out/"fence_inputs.csv",sorted(inputs,key=lambda x:x["file"]))
    for k,fn in (("frames","steps"),("streams","streams"),("events","events")):
        save(out/f"fence_{fn}.csv",[r for res in ordered for r in res[k]])
    save(out/"fence_submitted.csv",[res["summary"] for res in ordered])
    checks,diffs=[],[]
    for device in (6,7):
        row,diff=compare(results[base,device],results[candidate,device],args.self_check)
        checks.append(row)
        diffs.extend(diff)
        print(device,"saved ms",row["saved_start_to_completion_ms"],"overlap steps",
              row["both_overlap_steps"],"pass",row["pass"],flush=True)
    save(out/"fence_checks.csv",checks)
    summary={"self_check":args.self_check,"runs":args.runs,"checks":checks,"differences":diffs,
             "threshold_ms":None if args.self_check else 8,
             "pass":all(x["pass"] for x in checks)}
    (out/"fence_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    check(not diffs,"sequence mismatches",diffs)
    check(summary["pass"],"window, overlap or return-wait gate failed")
    print("PASS", "baseline self-check only" if args.self_check else "Level2 comparison")


if __name__=="__main__":
    main()
