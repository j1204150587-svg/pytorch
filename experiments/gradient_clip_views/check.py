"""Validate the two-rank inspect metadata. Only standard-library code runs.

    python -I -B -X utf8 check.py obs1
    python -I -B -X utf8 check.py obs1 --check

The timing of inspect and Python addresses are never used. Retain the original
update.json on any mismatch. A successful check concerns metadata and executed
Python branches, not completed device writes or numerical equivalence.
"""
import argparse
import csv
import io
import json
from pathlib import Path

HASHES = {
    "utils": "5e2c90f89ecabe2bd70ae807988ef1aa01f2aeb380ccdf4f749725335b1d871f",
    "train": "dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc",
    "engine": "e5d1e2642302fc092994dd4a4712a0d4c62c3541c632dcd93528281fd40dd1ec",
    "bf16": "6d7a7278e0b61fcc574b17962b9f10a8a1707ce2adefc6f24a78bc4b2477b21a",
    "overlay": "4ad5c8a4a7753aa3f69f8b55df83557879e3c25b65b8c81dc507ce97be0fdf4e",
    "checkpoint": "48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd",
    "observer": "56089386dd46ddfbc8d1bdc35f38385c0f3a7a5d6130e80b218bdaf3bab13a81",
}
ELF = "d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75"
FULL = 3009491280
HALF = FULL//2
F32 = "torch.float32"
BF16 = "torch.bfloat16"
LINES = [229,3492,3495,3500,3503,3508,335,458,460]
FUNCTIONS = {205:"run",229:"run",292:"run",3508:"allreduce_and_copy",335:"step",
             458:"update_lp_params",460:"update_lp_params",
             **{n:"allreduce_bucket" for n in (3492,3495,3500,3503)}}


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    def unique(items):
        row = dict(items)
        require(len(row)==len(items),("duplicate key",path))
        return row
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def identity(t):
    return (t["generation"],t["storage"],t["capacity"],t["offset"],t["bytes"],t["dtype"],t["device"])


def check_rank(root,rank):
    folder = root/f"rank00{rank}"
    doc = load(folder/"update.json")
    require(not doc["errors"] and doc["completed"] is True, (folder,"incomplete probe",doc["errors"]))
    require(doc["schema"]==1 and doc["hashes"]==HASHES and doc["rank"]==doc["worker"]==rank
            and doc["run"]==root.name and doc["world"]==2 and doc["warm"]==2 and doc["measured"]==3
            and doc["optimizer"]=="BF16_Optimizer" and doc["base"]=="FusedAdam"
            and doc["python"][:2]==[3,12] and doc["global_steps"]==5 and doc["skipped"]==0,
            (folder,"unexpected protocol, hashes or status"))
    rt,m = load(folder/"runtime.json"),load(folder/"metrics.json")
    require(rt["rank"]==rank and rt["world_size"]==2 and rt["warmup_steps"]==2
            and rt["seed"]==1234 and rt["batch_size_per_rank"]==1024 and rt["dense_parameters"]==FULL
            and rt["dense_optimizer"]==doc["optimizer"] and rt["dense_base_optimizer"]==doc["base"]
            and rt["deepspeed"]=="0.19.3" and list(rt["libtorch_npu"].values())==[ELF]
            and rt["profiled"]==m["profiled"]==False and not rt["audit_updates"] and not rt["audited_losses"]
            and m["global_steps"]==5 and m["steps"]==len(m["step_shapes"])==3 and m["skipped_steps"]==0,
            (folder,"workload"))
    records = doc["records"]
    require(records and len({r["thread"] for r in records})==1, (rank,"monitor thread"))
    require((records[0]["line"],records[0]["step"])==(205,-1)
            and (records[-1]["line"],records[-1]["step"])==(292,4), (rank,"training boundaries"))
    anchors = {}
    def tensor(t,ref,dtype,count,relative=None,exact=False):
        width = 4 if dtype==F32 else 2
        require(t["device"]==f"npu:{rank}" and t["dtype"]==dtype and t["contiguous"] is True
                and t["shape"]==[count] and t["stride"]==[1] and t["bytes"]==count*width
                and t["offset"]>=0 and t["offset"]+t["bytes"]<=t["capacity"]
                and all(type(t[k]) is int and t[k]>=0 for k in ("version","storage","generation"))
                and min(t["storage"],t["generation"])>0, (rank,"tensor metadata",t))
        require(t["same_storage"] is True and t["storage"]==ref["storage"]
                and t["capacity"]==ref["capacity"], (rank,"storage",t,ref))
        if relative is not None:
            require(t["offset"]==ref["offset"]+relative, (rank,"offset",t,ref))
        if exact:
            require(t["same_impl"] is True and identity(t)==identity(ref), (rank,"live anchor",t,ref))

    for r in records:
        require(FUNCTIONS.get(r["line"])==r["fn"] and r["groups"]==[1,1,1,1],
                (rank,"unexpected branch or groups",r["step"],r["fn"],r["line"]))
        for name in ("flat","part","hp","lp"):
            require(anchors.setdefault(name,identity(r[name]))==identity(r[name]),
                    (rank,r["step"],r["line"],"changed live generation",name))
        tensor(r["flat"],r["flat"],F32,FULL,0,True)
        tensor(r["part"],r["flat"],F32,HALF,rank*HALF*4)
        tensor(r["hp"],r["hp"],F32,HALF,0,True)
        tensor(r["lp"],r["lp"],BF16,FULL,0,True)
        require(len({r[k]["storage"] for k in ("flat","hp","lp")})==3,(rank,"anchor overlap"))
        if r["fn"]=="run":
            expected = {205:0,229:r["step"],292:5}[r["line"]]
            require(r["global_steps"]==expected and r["skipped"]==0,(rank,"step or skip",expected))
    body = records[1:-1]
    require([r["step"] for r in body]==sorted(r["step"] for r in body)
            and {r["step"] for r in body}==set(range(5)),(rank,"step sequence"))
    for step in range(5):
        rows = [r for r in body if r["step"]==step]
        lines = [r["line"] for r in rows]
        # A multi-line call can report both its callable load and CALL on 460.
        require(lines in (LINES,LINES+[460]) and (len(lines)==len(LINES) or rows[-2]["pc"]<rows[-1]["pc"]),
                (rank,step,"branch or anchor count",lines))
        _,ar,mul,post,ret,copy,adam,cast,gather = rows[:len(LINES)]
        for r in (ar,mul,post,ret):
            require(r["world"]==2 and r["gradient_average"]==True and r["predivide"]==1
                    and r["prescale"] in (False,None) and r["comm_dtype"]==F32 and r["count"]==1,
                    (rank,step,"scaling controls",r["line"]))
            for name in ("input","tensor","tensor_to_allreduce"):
                tensor(r[name],r["flat"],F32,FULL,0)
                require(identity(r[name])==identity(ar[name]), (rank,step,"reduction generation",name))
            require(r["tensor"]["generation"]==r["tensor_to_allreduce"]["generation"],
                    (rank,step,"dtype conversion"))
        before,after = (r["tensor_to_allreduce"]["version"] for r in (mul,post))
        require(mul["scale"]==mul["predivide"]/mul["world"]==0.5 and after==before+1
                and ret["tensor"]["version"]==after,(rank,step,"scale or version",before,after))
        require(copy["count"]==1 and identity(copy["allreduced"])==identity(ret["tensor"]),
                (rank,step,"bucket return"))
        for name in ("buf","synced","allreduced"):
            tensor(copy[name],copy["flat"],F32,FULL,0)
        tensor(adam["parameter"],adam["hp"],F32,HALF,0,True)
        for name in ("gradient","gradient_partition"):
            tensor(adam[name],adam["flat"],F32,HALF,rank*HALF*4)
            require(identity(adam[name])==identity(adam["part"]),(rank,step,"optimizer grad",name))
        for r in rows[7:]:
            require(r["partition_id"]==rank,(rank,step,"partition ID"))
            tensor(r["source"],r["hp"],F32,HALF,0,True)
            tensor(r["destination"],r["lp"],BF16,HALF,rank*HALF*2)
            require(identity(r["destination"])==identity(cast["destination"]),(rank,step,"BF16 partition"))
        yield dict(run=root.name,device=rank+6,step=step+1,measured=int(step>=2),
            world=mul["world"],gradient_average=int(mul["gradient_average"]),predivide=mul["predivide"],
            scale=mul["scale"],flat_generation=ar["flat"]["generation"],flat_storage=ar["flat"]["storage"],
            flat_offset_B=ar["flat"]["offset"],flat_bytes=ar["flat"]["bytes"],
            reduced_generation=ar["tensor_to_allreduce"]["generation"],
            before_ar_version=ar["tensor_to_allreduce"]["version"],before_mul_version=before,
            after_mul_version=after,copy_same_range=1,copy_same_impl=int(copy["buf"]["generation"]==copy["synced"]["generation"]),
            grad_generation=adam["gradient"]["generation"],grad_offset_B=adam["gradient"]["offset"],
            grad_bytes=adam["gradient"]["bytes"],grad_version=adam["gradient"]["version"],
            hp_generation=adam["hp"]["generation"],hp_before=adam["hp"]["version"],hp_after=cast["hp"]["version"],
            bf16_generation=cast["destination"]["generation"],bf16_offset_B=cast["destination"]["offset"],
            bf16_bytes=cast["destination"]["bytes"],bf16_before=cast["destination"]["version"],
            bf16_after=gather["destination"]["version"],gather_line_visits=lines.count(460))


def clipping(root):
    rows=[]
    views=[]
    for rank in (0,1):
        doc=load(root/f"rank00{rank}"/"update.json")
        visits=doc["visits"]
        require([z["step"] for z in visits]==[s for s in range(5) for _ in range(661)],("visits",rank,len(visits)))
        for s in range(5):
            base=[z for z in doc["records"] if z["step"]==s]
            cp,ad=[z for z in base if z["line"] in (3508,335)]
            flat=cp["flat"]
            obs=visits[661*s:661*(s+1)]
            require([z["line"] for z in obs]==[927]*330+[987]*330+[988],("lines",rank,s))
            require(all(z["thread"]==cp["thread"] and z["storage"]==flat["storage"] for z in obs),"owner")
            start=flat["version"]+1
            require([z["version"] for z in obs]==[start]*330+list(range(start,start+331)),("versions",rank,s))
            require(ad["flat"]["version"]==start+330,("write count",rank,s))
            off=flat["offset"]
            half=off+HALF*4
            targets=[]
            for i,(x,y) in enumerate(zip(obs[:330],obs[330:660])):
                t=x["item"]
                u=y["item"]
                k=y["coef"]
                require(x["index"]==i and x["view"] and y["view"] and identity(t)==identity(u),("view",i))
                require(t["version"]==start and u["version"]==start+i,("detached version",i))
                require(not y["graph"] and k["device"]==flat["device"] and k["storage"]!=flat["storage"]
                        and k["bytes"]==4 and k["dtype"]==F32 and identity(k)==identity(obs[330]["coef"]),("coef",i))
                require(t["same_storage"] and u["same_storage"] and t["storage"]==flat["storage"] and
                        t["dtype"]==F32 and t["device"]==flat["device"] and t["stride"]==[1] and
                        t["shape"]==[t["bytes"]//4] and t["bytes"]>0 and t["contiguous"],("storage",i))
                lo=t["offset"]
                hi=lo+t["bytes"]
                require(lo==off,("coverage",s,i,off,lo))
                local=max(0,min(hi,ad["gradient"]["offset"]+HALF*4)-max(lo,ad["gradient"]["offset"]))
                if local:
                    targets.append(i)
                views.append(dict(run=root.name,device=rank+6,step=s+1,index=i,offset_B=lo,length_B=hi-lo,
                                  local_B=local,generation=t["generation"],norm_version=start,clip_before=u["version"]))
                off=hi
            require(off-flat["offset"]==FULL*4 and sum(v["local_B"] for v in views[-330:])==HALF*4,"range")
            rows.append(dict(run=root.name,device=rank+6,step=s+1,measured=int(s>=2),norm=330,clip=330,
                         all_B=off-flat["offset"],local_B=HALF*4,first_local=targets[0],last_local=targets[-1],
                         remaining=329-targets[-1],edges=sum(v["offset_B"]<half<v["offset_B"]+v["length_B"] for v in views[-330:]),
                         before_copy=flat["version"],before_clip=start,before_adam=ad["flat"]["version"]))
    return rows,views

def dump(rows,out,check):
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    if check:
        require(out.read_bytes()==s.getvalue().encode(),("table",out))
    else:
        with out.open("xb") as f:
            f.write(s.getvalue().encode())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    root=args.run.resolve()
    rows=[row for rank in (0,1) for row in check_rank(root,rank)]
    stats,views=clipping(root)
    dump(stats,root/"clip.csv",args.check)
    dump(views,root/"views.csv",args.check)
    out=args.out or root/"update_steps.csv"
    stream=io.StringIO(newline="")
    w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data=stream.getvalue().encode()
    if args.check:
        require(out.read_bytes()==data,("table changed",out))
    else:
        with out.open("xb") as f:
            f.write(data)
    print("UPDATE_METADATA_OK",root.name,len(rows),"verified" if args.check else "written")


if __name__=="__main__":
    main()
