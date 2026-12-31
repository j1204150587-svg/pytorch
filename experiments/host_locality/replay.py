"""Rebuild the compact locality tables from the local Q67 D+R archives."""
import argparse
import ast
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import statistics as st
import tarfile

HERE = Path(__file__).resolve().parent
P = C = None
indices = {}
ELF = "d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75"
MASK = [{242,248,252,253,254,255,257,259},{262,263,265,268,269,270,275,276}]
FIELDS = ["history_ids","history_valid","candidate_to_sample","dense_features",
          "numeric_features","lookup_ids","targets"]
if not __debug__:
    raise RuntimeError("Please enable assertions")


def inventory(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest,path
    index = {}
    for line in raw.decode().splitlines():
        val,name = line.split("  ",1)
        assert name not in index
        index[name] = val
    return index


def setup(root):
    global P,C
    P = root / "Qwen3-MoE-Infra67-private/evidence"
    C = root / "Qwen3-MoE-Infra67-crossover/evidence"
    for path,pin in [(P,"b97cb479abf707ba865dbeb975c98746b237166c2d78ea984048a418446b6d24"),
                     (C,"1bd6a21292add20d004f127a9e9221a64184c668275110094a4cff91b0b82dd3")]:
        indices[path] = inventory(path / "results.sha256",pin)


def read(root,path):
    raw = (root/path).read_bytes()
    assert sha256(raw).hexdigest() == indices[root][path],path
    return raw.decode("utf-8",errors="replace")


def table(root,path):
    return list(csv.DictReader(io.StringIO(read(root,path))))


def check_entry():
    for path in ("workload/synthetic_data.py","workload/train.py","obs/observe.py",
                 "workload/configs/customer_proxy.json","affinity.sh","run.sh"):
        assert read(P,path)==read(C,path),path
    config = json.loads(read(P,"workload/configs/customer_proxy.json"))
    assert (config["dense_width"],config["numeric_encoding_shape"][0],len(config["tables"]),
            len(config["task_latent_groups"]),config["history_max_length"])==(2328,429,17,14,32)
    train = ast.parse(read(P,"workload/train.py"))
    transfers = sorted((v.lineno,v) for v in ast.walk(train) if isinstance(v,ast.Call)
                       and 235<=v.lineno<=241 and isinstance(v.func,ast.Attribute)
                       and v.func.attr=="to")
    assert [n for n,v in transfers]==list(range(235,242))
    for key,(_,v) in zip(FIELDS,transfers):
        assert v.func.value.value.id=="batch" and v.func.value.slice.value==key
        assert not v.keywords and len(v.args)==1 and v.args[0].id=="device"
    synthetic=read(P,"workload/synthetic_data.py")
    assert "pin_memory" not in synthetic and "non_blocking" not in synthetic
    topo=read(C,"refs/topology.log").splitlines()
    assert {int(t.split()[0]) for t in topo[3:19] if t.endswith("240-279")}==MASK[0]|MASK[1]
    assert any("index3 Unified 3 71680K" in t for t in topo)
    assert "OMP_NUM_THREADS=2" in read(P,"run.sh")


def metrics(root,run,r,profiled):
    log=read(root,run+".log")
    assert all(k in log for k in ("CHECKPOINT_SIDE 1","ADDR_CONF INPUT 1","SCRATCH_CONF 0","EPOCH_CONF 0",ELF))
    if root==P:
        assert "PRIVATE_CONF 0" in log
    folder=f"{run}/rank00{r}/"
    meta=json.loads(read(root,folder+"runtime.json"))
    assert meta["rank"]==r and meta["device"]==f"npu:{r}" and meta["profiled"]==profiled
    assert meta["batch_size_per_rank"]==1024 and meta["seed"]==1234 and meta["world_size"]==2
    assert meta["encoder_layers"]==28 and meta["num_experts"]==32 and meta["top_k"]==5
    assert meta["torch"]=="2.10.0+cpu" and meta["torch_npu"].endswith("38e483e.hstu5.default1")
    assert meta["switches"]["TASK_QUEUE_ENABLE"]=="1" and list(meta["libtorch_npu"].values())==[ELF]
    data=json.loads(read(root,folder+"metrics.json"))
    assert data["skipped_steps"]==0 and data["profiled"]==profiled
    assert (meta["warmup_steps"],data["steps"])==((3,3) if profiled else (10,50))
    return data["step_shapes"]


def nsec(ms):
    return round(Decimal(str(ms))*1_000_000)


def stat(vals):
    quant=st.quantiles(vals,n=100,method="inclusive")
    return dict(zip(("min","mean","p50","p95","p99","max"),
        [round(x,6) for x in (min(vals),st.mean(vals),st.median(vals),quant[94],quant[98],max(vals))]))


def phases(root,out):
    local = []
    if root==P:
        comparison=table(P,"paired_bp_phase.csv")
        full=table(P,"paired_bp_health.csv")
        names=sorted({v["run"] for v in comparison if v["arm"]=="b"})
        assert len(names)==8
    else:
        local=table(C,"refs/locality.csv")+table(C,"refs/locality2.csv")
        full=table(C,"interval_health.csv")
        names=["p1b","p2b"]
    health=table(root,"health.csv")
    seen={}
    for run in names:
        arms=[]
        for rank in (0,1):
            shapes=metrics(root,run,rank,False)
            if rank not in seen:
                seen[rank]=shapes
            assert shapes==seen[rank] and len(shapes)==50
            key=dict(study=root.parent.name.split("-")[-1],run=run,device=6+rank)
            folder=f"{run}/rank00{rank}/"
            raw=json.loads(read(root,folder+"phases.json"))
            assert (raw["rank"],raw["warmup"],raw["mode"],raw["skipped"])==(rank,10,"phase",0)
            seq=raw["records"]
            assert len(seq)==60
            marks=[]
            for step,(row,shape) in enumerate(zip(seq[10:],shapes),11):
                start=row["begin_ns"]+nsec(row["batch"])+nsec(row["shape"])
                finish=start+nsec(row["h2d"])
                lookup=finish+nsec(row["zero"])
                assert start < finish < lookup < row["end_ns"]
                n=shape["candidates"]
                assert 2048 <= n <= 7168 and shape["samples"]==1024
                item=dict(**key,step=step,candidates=n,dense_bytes=2328*4*n,numeric_bytes=429*4*n,
                          start_ns=start,finish_ns=finish,lookup_ns=lookup,h2d_ms=row["h2d"])
                marks.append(item)
                out["steps"].append(item)
            arms.append(marks)
            obs=[v["h2d_ms"] for v in marks]
            norm=[v["h2d_ms"]*4608/v["candidates"] for v in marks]
            if root==P:
                ref,=[v for v in comparison if v["run"]==run and int(v["device"])==6+rank]
                assert abs(float(ref["h2d"])-st.mean(obs)) < 1e-8
            monitor,=[v for v in full if v["run"]==run and v["rank"]==str(rank)]
            rows=[v for v in health if v["run"]==run and v["worker"]==str(rank)
                  and monitor["start_sample"]<=v["local_time"]<=monitor["end_sample"]]
            assert len(rows)==int(monitor["n"]) and len(set(v["pid"] for v in rows))==1
            assert {int(x["cpu"]) for x in rows} <= MASK[rank]
            pages=[v for v in local if v["run"]==run and v["rank"]==str(rank)]
            percent=""
            if root==C:
                assert len(pages)==3 and all(v["pid"]==rows[0]["pid"] for v in pages)
                percent=round(100*sum(int(v["local_pages"]) for v in pages)/sum(
                    int(v["total_pages"]) for v in pages),4)
            failures=int(rows[-1]["major_faults"])-int(rows[0]["major_faults"])
            assert failures==int(monitor["faults"])
            def shift(z):
                return round(st.mean(z[::2])-st.mean(z[1::2]),6)
            out["process"].append(dict(**key,**stat(obs),over76=sum(x>7.6 for x in obs),
                warmup3_10_min=min(x["h2d"] for x in seq[2:10]),
                warmup3_10_max=max(x["h2d"] for x in seq[2:10]),
                odd_even_ms=shift(obs),odd_even_scaled_ms=shift(norm),
                odd_slower=sum(x>y for x,y in zip(obs[::2],obs[1::2])),
                hardware_samples=len(rows),distinct_cpus=len(set(v["cpu"] for v in rows)),
                node6_min_GiB=round(min(int(v["node6_free_kb"]) for v in rows)/(1<<20),4),
                major_fault_delta=failures,anonymous_node6_pct=percent))
        budget=[]
        for a,b in zip(*arms):
            assert a["step"]==b["step"]
            before=b["start_ns"]-a["start_ns"]
            after=b["lookup_ns"]-a["lookup_ns"]
            early=max(v["lookup_ns"]-nsec(v["h2d_ms"]) for v in (a,b))
            cap=(max(a["lookup_ns"],b["lookup_ns"])-early)/1e6
            assert min(a["h2d_ms"],b["h2d_ms"])<=cap<=max(a["h2d_ms"],b["h2d_ms"])
            budget.append(cap)
            out["arrival"].append(dict(study=a["study"],run=run,step=a["step"],
                start_skew_ns=before,lookup_skew_ns=after,flip=int(before*after<0),
                h2d6_ms=a["h2d_ms"],h2d7_ms=b["h2d_ms"],
                combined_dense_bytes=a["dense_bytes"]+b["dense_bytes"],ideal_ms=cap))
        out["budget"].append(dict(study=a["study"],run=run,**stat(budget),
            flips=sum(x["flip"] for x in out["arrival"][-50:])))


def trace(payload,run,rank,out):
    rows=json.loads(payload)
    if isinstance(rows,dict):
        rows=rows["traceEvents"]
    def ns(t):
        return round(Decimal(str(t))*1000)
    def a(x):
        return ns(x["ts"])
    def b(x):
        return a(x)+ns(x["dur"])
    scopes=sorted((x for x in rows if x["name"]=="jagged_input_and_h2d" and x["ph"]=="X"),key=a)
    shapes=metrics(P,run,rank,True)
    assert len(scopes)==len(shapes)==3
    pins=("pin_memory","pinned","mallochost","hostmalloc","hostregister","registerhost")
    events=("aten::to","aten::_to_copy","aten::copy_","aten::empty_strided","empty_tensor",
            "AscendCL@aclrtSynchronizeStream","AscendCL@aclrtMemcpy","Runtime@MemCopySync")
    relevant=sorted([x for x in rows if x["ph"]=="X" and (
        x["name"] in events or x.get("cat") in ("enqueue","dequeue") or
        any(k in x["name"].lower() for k in pins))],key=a)
    for step,(scope,shape) in enumerate(zip(scopes,shapes),4):
        tid=scope["tid"]
        win=[x for x in relevant if a(scope)<=a(x) and b(x)<=b(scope)]
        calls=[x for x in win if x["name"]=="aten::to" and x["tid"]==tid][-7:]
        assert len(calls)==7 and all(b(u)<=a(v) for u,v in zip(calls,calls[1:]))
        assert len([x for x in win if x["name"]=="AscendCL@aclrtMemcpy"])==7
        lo,hi=a(calls[0]),b(calls[-1])
        k=dict(run=run,device=6+rank,step=step)
        total=sync=large=alloc=0
        for label,call in zip(FIELDS,calls):
            seg=[v for v in win if a(v)>=a(call) and b(v)<=b(call) and v["tid"]==tid]
            def one(name):
                v,=[v for v in seg if v["name"]==name]
                return v
            _,tos,copy,empty,inner,barrier,mem,rt=map(one,events)
            assert a(tos)<=a(empty)<=a(inner)<=b(inner)<=b(empty)<=a(copy)<=a(barrier)
            assert b(barrier)<=a(mem)<=a(rt)<=b(rt)<=b(mem)<=b(copy)<=b(tos)
            cost=b(mem)-a(mem)
            total+=cost
            sync+=b(barrier)-a(barrier)
            alloc+=b(empty)-a(empty)
            if label in ("dense_features","numeric_features"):
                large+=cost
            out["calls"].append(dict(**k,field=label,start_ns=a(call)-lo,end_ns=b(call)-lo,
                sync_ns=b(barrier)-a(barrier),memcpy_ns=cost,runtime_ns=b(rt)-a(rt),
                empty_strided_ns=b(empty)-a(empty),empty_tensor_ns=b(inner)-a(inner)))
        hit=[x for x in win if any(p in x["name"].lower() for p in pins)]
        others=[v for v in win if v.get("cat")=="enqueue" and lo<=a(v)<hi and v["tid"]!=tid]
        assert all(v["name"]=="Enqueue@destroy_event" for v in others)
        out["trace"].append(dict(**k,span_ns=hi-lo,other_destroy=len(others),
            sync_ns=sync,memcpy_ns=total,dense_and_numeric_ns=large,empty_strided_ns=alloc,
            remainder_ns=hi-lo-sync-total-alloc,pins_in_scope=len(hit),
            pin_in_trace=sum(any(p in v["name"].lower() for p in pins) for v in relevant),
            my_enqueues=sum(v.get("cat")=="enqueue" and lo<=a(v)<hi and v["tid"]==tid for v in win),
            all_enqueues=sum(v.get("cat")=="enqueue" and lo<=a(v)<hi for v in win)))


def read_traces(out):
    refs=inventory(P.parent/"refs/traces.sha256",
        "1c8107d09996d635f12fd8ccde6cd68ff4dc99f9f9440b9db43b2b6b5de5e7e4")
    path=P.parent/"preview.tgz"
    digest=sha256()
    with path.open("rb") as fp:
        for block in iter(lambda:fp.read(1<<20),b""):
            digest.update(block)
    assert digest.hexdigest()=="dc71b6b88a35e653d45d1b2f2b767ddb565a5156f836d0186d9b3f34f9c4bda0"
    wanted={(run,rank) for run in ("db","d2b") for rank in (0,1)}
    with tarfile.open(path,"r|gz") as tf:
        for item in tf:
            name=item.name.removeprefix("./")
            if not name.endswith("/trace_view.json"):
                continue
            run,folder,_=name.split("/",2)
            if run not in ("db","d2b"):
                continue
            rank=int(folder[-1])
            wanted.remove((run,rank))
            raw=tf.extractfile(item).read()
            assert sha256(raw).hexdigest()==refs[name]
            print(run,rank,flush=True)
            trace(raw,run,rank,out)
            del raw
    assert not wanted and len(out["calls"])==84
    assert sum(v["other_destroy"] for v in out["trace"])==2


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--root",type=Path,required=True,help="Directory containing both original archives")
    args=parser.parse_args()
    setup(args.root)
    out={k:[] for k in ("steps","process","arrival","budget","trace","calls")}
    check_entry()
    phases(P,out)
    phases(C,out)
    read_traces(out)
    # Export host durations and sizes only. The two workers share the same
    # monotonic clock on this machine. Each step uses the earlier H2D as zero.
    origin={}
    for v in out["steps"]:
        key=v["run"],v["step"]
        origin[key]=min(origin.get(key,v["start_ns"]),v["start_ns"])
    for v in out["steps"]:
        for k in ("start_ns","finish_ns","lookup_ns"):
            v[k]-=origin[v["run"],v["step"]]
        for k in ("candidates","numeric_bytes"):
            del v[k]
    digests=[]
    def write(name,blob):
        if args.check:
            assert (HERE/name).read_bytes()==blob,name
        else:
            with (HERE/name).open("xb") as fp:
                fp.write(blob)
    for name,records in out.items():
        buf=io.StringIO(newline="")
        f=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator="\n")
        f.writeheader()
        f.writerows(records)
        blob=buf.getvalue().encode()
        write(name+".csv",blob)
        digests.append(f"{sha256(blob).hexdigest()}  {name}.csv\n")
    write("results.sha256","".join(digests).encode())
    for group in ("private","crossover"):
        seq=[v for v in out["arrival"] if v["study"]==group]
        print(group,"ideal lookup entry gain in ms",stat([v["ideal_ms"] for v in seq]))
        print("dense MiB",stat([v["combined_dense_bytes"]/(1<<20) for v in seq]))
        print("arrival order changes",sum(v["flip"] for v in seq),len(seq))
    for name in ("span","sync","memcpy","dense_and_numeric","empty_strided","remainder"):
        print(name,"ms",stat([v[name+"_ns"]/1e6 for v in out["trace"]]))
    print("all tables checked" if args.check else "all tables written")


if __name__=="__main__":
    main()
