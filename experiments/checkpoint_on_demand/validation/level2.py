"""Q67 demand Level2: check conditional observation, physical streams, launches and HCCL."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import tarfile
from typing import NamedTuple

from common import ARMS, check, code, read, reuse, save, setup, train

LAUNCH = ("AscendCL@aclrtLaunchKernelWithHostArgs","Runtime@KernelLaunchWithHandle",
          "AscendCL@aclrtMemcpyAsync")
FIELDS = ("Name","Type","Accelerator Core","Block Num","Input Shapes","Input Data Types",
          "Input Formats","Output Shapes","Output Data Types","Output Formats")
STEPS = (4,5,6)


def ns(v):
    return round(Decimal(v)*1000)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def sources(root,names,archive):
    expected = {(n,rank,k) for n in names for rank in (0,1) for k in ("kernel_details.csv","trace_view.json")}
    manifest = root/"traces.sha256"
    hashes = {p:d for d,p in (x.split("  ",1) for x in read(manifest).splitlines())} if manifest.exists() else {}
    def item(path,data):
        parts = path.split("/")
        key = parts[0],int(parts[1][-1]),parts[-1]
        h = hashlib.sha256(data).hexdigest()
        check(key in expected and (not hashes or hashes.get(path)==h),("missing digest, changed or duplicate",path))
        expected.remove(key)
        return (*key,data,dict(file=path,sha256=h,manifest=bool(hashes)))
    if archive:
        with tarfile.open(archive,"r:gz") as tf:
            for m in tf:
                path=m.name.removeprefix("./")
                p=path.split("/")
                if len(p)>2 and p[0] in names and p[1] in ("rank000","rank001") and p[-1] in ("kernel_details.csv","trace_view.json"):
                    check(m.isfile(),path)
                    yield item(path,tf.extractfile(m).read())
    else:
        for name,j,k in sorted(expected):
            path,=(root/name/f"rank00{j}").rglob(k)
            yield item(path.relative_to(root).as_posix(),path.read_bytes())
    check(not expected,expected)


class Kernel(NamedTuple):
    a:int
    b:int
    sid:int
    task:int
    sig:tuple

    @property
    def kind(self):
        return self.sig[1]


def kernels(raw,dev):
    data = defaultdict(list)
    for x in csv.DictReader(io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig")):
        if x["Name"].startswith("hcom_"):
            continue
        check(int(x["Device_id"])==dev,("device",dev))
        a = ns(x["Start Time(us)"])
        data[int(x["Step Id"])+1].append(Kernel(a,a+ns(x["Duration(us)"]),int(x["Stream ID"]),
                                                int(x["Task ID"]),tuple(x[f] for f in FIELDS)))
    check(sorted(data)==list(STEPS),list(data))
    return data


def trace(raw):
    from trace_stats import events
    enq,launch,comm,ag,host,windows = [],[],[],[],[],[]
    waits,records = Counter(),Counter()
    dev,ids = {},{}
    for x in events(io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig")):
        n = x.get("name","")
        if n=="process_name":
            ids[x["args"]["name"]] = x["pid"]
        if x.get("ph")!="X":
            continue
        v = x.get("args",{})
        if x.get("cat")=="enqueue":
            enq.append((int(v["correlation_id"]),n))
        elif n in LAUNCH:
            launch.append((ns(x["ts"]),n))
        elif n.startswith("ProfilerStep#"):
            windows.append(int(n[13:])+1)
        elif n.startswith("hcom_"):
            a=ns(x["ts"])
            comm.append((a,n.split("__")[0],v["data_type"],v["count"],v["rank_size"],v["alg_type"],x["pid"]))
            if n.startswith("hcom_allGather"):
                check(v["count"]==1504745640 and v["data_type"]=="BFP16",n)
                ag.append((a,a+ns(x["dur"]),v["connection_id"]))
        elif n=="c10d::_allgather_base_":
            host.append((ns(x["ts"]),ns(x["dur"])))
        elif "Task Type" in v:
            sid=x["tid"]
            if n=="EVENT_WAIT":
                waits[sid]+=1
            if n=="EVENT_RECORD":
                records[sid]+=1
            if v["Task Type"].startswith(("AI_","MIX_","KERNEL")):
                key = (ns(x["ts"]),sid,v["Task Id"])
                check(key not in dev,("duplicate kernel",key))
                dev[key]=(n,ns(x["dur"]),x["pid"])
    check(sorted(windows)==list(STEPS) and len(comm)==19 and len(ag)==len(host)==3,("HCCL",windows,len(comm),len(ag),len(host)))
    check(all(x[-1]==ids["Communication"] and x[-2]=="RING-RING-NHR" and x[-3]==2 for x in comm),"communication")
    check(all(x[-1]==ids["Ascend Hardware"] for x in dev.values()),"hardware")
    ne=[n for _,n in sorted(enq) if not n.endswith("_event")]
    acl=[n for _,n in sorted(launch)]
    calls=[x[1:-1] for x in sorted(comm)]
    check(len(enq)==len({k for k,_ in enq}),"queue ids")
    result=dict(enqueue=len(enq),non_event=len(ne),op_sha=digest(ne),hostargs=acl.count(LAUNCH[0]),
                handle=acl.count(LAUNCH[1]),copies=acl.count(LAUNCH[2]),acl_sha=digest(acl),comm=len(comm),
                comm_sha=digest(calls),event_wait=sum(waits.values()),event_record=sum(records.values()))
    return dict(row=result,waits=waits,ag=sorted(ag),dev=dev,queue=ne)


def union(rows):
    tail = total = 0
    for x in sorted(rows):
        total += max(0,x.b-max(tail,x.a))
        tail = max(tail,x.b)
    return total/1e6


def restore(main,integer,tag):
    # Offline landmarks only. Restore the moved kernels to B's logical main-stream order.
    pairs = [j for j,x in enumerate(main) if x.kind=="GroupedMatmul"][:56]
    check(len(pairs)==56,(tag,"forward matrix markers"))
    attach = {}
    frames = []
    for j in range(28):
        first,second = pairs[2*j:2*j+2]
        anchor = next(k for k in range(first-1,-1,-1) if main[k].kind=="ScatterElementsV2")
        if integer:
            div,rg,sc = integer[3*j:3*j+3]
            check(main[anchor+1].kind==main[second+1].kind=="GatherV3",(tag,j,"gathers"))
            attach[anchor]=[div]
            attach[second]=[rg,sc]
            consumer=main[second+1]
        else:
            div=main[anchor+1]
            rg,sc,consumer=main[second+1:second+4]
        check([x.kind for x in (div,rg,sc,consumer)]==["FloorDiv","Range","ScatterElements","GatherV3"]
              and sc.sig[2]=="AI_CPU" and div.b<=main[anchor+(1 if integer else 2)].a+1
              and sc.b<=consumer.a+1,(tag,j,"integer order"))
        primary = main[anchor]
        frames.append(dict(**tag,frame=j,stream=sc.sid,scatter_task=sc.task,scatter_ns=sc.a,
                           scatter_us=(sc.b-sc.a)/1000,primary_ns=primary.a,consumer_ns=consumer.a,
                           overlap_us=max(0,min(primary.b,sc.b)-max(primary.a,sc.a))/1000,
                           tail_us=(consumer.a-main[second].b)/1000))
    logical = [y.sig for j,x in enumerate(main) for y in [x,*attach.get(j,[])]]
    return logical, frames


def inspect(name,rank,data,trace_data):
    k=code(name)
    d,r,i=ARMS[k]
    stage=r*rank
    tag=dict(run=name,device=6+rank)
    host=trace_data["row"]
    check((host["non_event"],host["hostargs"],host["handle"],host["copies"])==
          (33944+3*stage,37804+3*stage,3,2160-rank),(tag,"launch counts",host))
    hardware=trace_data["dev"]
    steps,frames,normal,streams,raw_streams=[],[],[],[],[]
    inventory = []
    # Stage adds one ordinary copy immediately before each AllGather on rank 1.
    # The original unmodified sequence remains mandatory for B, C and E.
    queue = trace_data["queue"].copy()
    if stage:
        positions=[j for j,n in enumerate(queue) if n=="Enqueue@HcclAllGather"]
        check(len(positions)==3 and all(j and queue[j-1]=="Enqueue@aclnnInplaceCopy" for j in positions),
              (tag,"stage queue anchors",positions))
        for j in reversed(positions):
            del queue[j-1]
    for step in STEPS:
        group=dict(**tag,step=step)
        rows=data[step]
        by=defaultdict(list)
        for x in sorted(rows):
            name_on_trace,dur,_=hardware.pop((x.a,x.sid,x.task))
            check(name_on_trace==x.sig[0] and abs(x.b-x.a-dur)<=1,(group,"kernel trace",x))
            by[x.sid].append(x)
        check(len(rows)==12602+(step==4)+stage and len(by)==1+d+i,(group,"kernel streams",[(s,len(v)) for s,v in by.items()]))
        main=by[47]
        branch=next((v for v in by.values() if len(v)==84),[])
        replay=next((v for v in by.values() if len(v)==2688),[])
        check(len(branch)==84*i and len(replay)==2688*d and len(main)+len(replay)+len(branch)==len(rows),group)
        logical,detail=restore(main,branch,group)
        frames.extend(detail)
        normal.append([logical,[x.sig for x in replay]])
        streams.append({sid:len(xs) for sid,xs in by.items()})
        raw_streams.append({sid:[x.sig for x in xs] for sid,xs in by.items()})
        adam,=[j for j,x in enumerate(main) if x.sig[0]=="ApplyAdamW1"]
        cast=main[adam+1]
        after=main[adam+2+stage]
        check(cast.kind=="Cast" and after.kind=="ZerosLike" and main[adam+3+stage].kind=="ZerosLike",(group,"stage edges"))
        a,b,cn=trace_data["ag"][step-4]
        move=main[adam+2] if stage else None
        if move:
            check(move.kind=="TensorMove" and move.sig[0]=="aclnnInplaceCopy_TensorMoveAiCore_TensorMove"
                  and move.sig[4]==move.sig[7]=='"1504745640"' and move.sig[5]==move.sig[8]=="DT_BF16"
                  and move.a>=cast.b-1 and move.b<=a+1,(group,"staged copy"))
        inventory.append(digest(sorted(x.sig for x in rows if x is not move)))
        check(cast.b<=a+1 and b<=after.a+1,(group,"AllGather chronology"))
        steps.append(dict(**group,kernels=len(rows),main=len(main),replay=len(replay),integer=len(branch),
                          streams=json.dumps(streams[-1],sort_keys=True),union_ms=union(rows),main_ms=union(main),
                          replay_ms=union(replay),integer_ms=union(branch),stage=stage,
                          stage_task=move.task if move else None,stage_ns=move.a if move else None,
                          stage_ms=(move.b-move.a)/1e6 if move else 0,connection=cn,ag_ns=a,ag_ms=(b-a)/1e6,
                          cast_to_zero_ms=(after.a-cast.b)/1e6,logical_sha=digest(normal[-1])))
    check(not hardware and len(set(map(digest,streams[1:])))==1,(tag,"device coverage or stream drift"))
    wait=trace_data["waits"]
    int_wait=wait[branch[0].sid] if branch else 0
    record=dict(**tag,**host,kernels=sum(x["kernels"] for x in steps),integer_wait=int_wait,
                stage_hits=sum(x["stage"] for x in steps),stream_sha=digest(raw_streams),logical_sha=digest(normal),
                base_queue_sha=digest(queue),base_inventory_sha=digest(inventory))
    check(int_wait==84*(2*i-reuse(k)) and wait[47]==19+84*d+168*i and
          host["event_wait"]==38+87*d+336*i-84*reuse(k),(tag,"unexpected device waits",wait,record))
    return record,steps,frames


def compare_runs(names,records):
    checks=[]
    for rank in (6,7):
        by={r["run"]:r for r in records if r["device"]==rank}
        check(set(by)==set(names),(rank,"missing Level2 records"))
        for j,left in enumerate(names):
            for right in names[j+1:]:
                a,b=by[left],by[right]
                same={f"same_{k}":a[k]==b[k] for k in ("non_event","op_sha","comm","comm_sha","hostargs",
                                                       "handle","copies","acl_sha","logical_sha","kernels","stage_hits",
                                                       "base_queue_sha","base_inventory_sha")}
                ka,kb=code(left),code(right)
                exact=ARMS[ka]==ARMS[kb]
                physical=a["stream_sha"]==b["stream_sha"]
                across_off=ARMS[ka][:2]!=ARMS[kb][:2]
                if across_off:
                    # A differs by replay and staging. Keep this separate from
                    # the strict B/C/E equivalence tests, never claim identical
                    # physical streams or ACL order across that change.
                    passed=all(same["same_"+key] for key in (
                        "comm","comm_sha","handle","copies","base_queue_sha","base_inventory_sha"))
                else:
                    passed=all(same.values()) and (not exact or physical)
                checks.append(dict(control=left,candidate=right,device=rank,**same,
                                   raw_streams_equal=physical,
                                   wait_delta=b["event_wait"]-a["event_wait"],
                                   record_delta=b["event_record"]-a["event_record"],
                                   comparison="off_inventory" if across_off else "physical" if exact else "logical",
                                   passed=passed))
    return checks


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path("."))
    cli.add_argument("--out",type=Path,default=Path("validation_out"))
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--runs",nargs="+",default=["db","dc","de"])
    args=cli.parse_args()
    root,out,names=args.root,args.out,args.runs
    check(len(names)==len(set(names))>=2,names)
    setup(root,level2=True)
    refs={}
    for name in names:
        train(root,name,True,refs)
    state=defaultdict(dict)
    inputs,records,steps,frames=[],[],[],[]
    for name,rank,file,raw,source in sources(root,names,args.archive):
        inputs.append(source)
        key=name,rank
        if file=="kernel_details.csv":
            state[key]["data"]=kernels(raw,rank+6)
        else:
            state[key]["trace_data"]=trace(raw)
        del raw
        if len(state[key])==2:
            record,part,detail=inspect(name,rank,**state.pop(key))
            records.append(record)
            steps.extend(part)
            frames.extend(detail)
            print(record,flush=True)
    check(len(records)==2*len(names) and len(frames)==168*len(names),"incomplete traces")
    checks=compare_runs(names,records)
    for label,rows in (("inputs",inputs),("submitted",records),("steps",steps),("frames",frames),("checks",checks)):
        rows.sort(key=lambda r:tuple(r.get(k,"") for k in ("run","device","step","frame","file")))
        save(out/f"ov_l2_{label}.csv",rows)
    check(all(x["passed"] for x in checks),[x for x in checks if not x["passed"]])
    print("PASS Level2",names,"steps",len(steps),"frames",len(frames))


if __name__=="__main__":
    main()
