"""Check physical submissions and CPU-only queue work at the end of ranking_backward.
Python 3.11+, pinned companion ingest.py from checkpoint_first_node/l2.
"""
import argparse
from pathlib import Path
import sys
import csv
import io
import json
from collections import defaultdict
from hashlib import sha256
from types import SimpleNamespace
from statistics import median
from math import ceil

def table(base,name,rows,check):
    dst=base/name
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    if check:
        assert dst.read_bytes()==s.getvalue().encode(),name
    else:
        with dst.open("xb") as f:
            f.write(s.getvalue().encode())

def replay(folder,base,check):
    src=folder/"l2"/"ingest.py"
    assert sha256(src.read_bytes()).hexdigest()=="a37896dce268d68713ef31d3da57cd39b0a3981b1b31e11d45c17ccb7a9b576a"
    sys.path.insert(0,str(src.parent))
    from ingest import Trace, sources, Span, ns, one, STEPS
    args=SimpleNamespace(archive=folder/"preview.tgz",manifest=folder/"refs/traces.sha256",
        archive_sha256="5ace52dcf64a94d998c8b9c63046791fe48741805d83920fd5c34095994d3a50",
        manifest_sha256="b8edf02ff04c7e9b5edd3d0148d3e918aaa0529c77d2747a289c31ba5e0321b8")
    runs=["db","dn","d2n","d2b"]
    rows=[]
    def backwards(blob):
        doc=json.loads(blob)
        if isinstance(doc,dict):
            doc=doc["traceEvents"]
        return sorted(Span(ns(x["ts"]),ns(x["ts"])+ns(x["dur"]),x["tid"],x["name"],-1,-1)
               for x in doc if x["name"]=="ranking_backward" and x["ph"]=="X" and x["tid"]==x["pid"])
    for run,d,raw,_ in sources(args,defaultdict(list),runs):
        bw=backwards(raw["trace_view.json"])
        t=Trace(raw["trace_view.json"])
        groups=t.kernels(raw["kernel_details.csv"],d)
        assert len(bw)==3
        for step,scope,cpu in zip(STEPS,bw,t.cpu):
            assert scope.inside(cpu)
            group=groups[step]
            hw=sorted(x for x in t.by_step[step] if x.sid==47)
            mul=one(x for x in hw if x.n.startswith("aclnnInplaceMuls_") and
                    group[x][4:6]==('"3009491280;"',"FLOAT;FLOAT") and group[x][7:9]==('"3009491280"',"FLOAT"))
            q,p,acl=t.link(mul)
            assert q.n=="Enqueue@aclnnInplaceMuls" and q.inside(scope)
            pos=t.queue.index(q)
            copy,norm=t.queue[pos+1:pos+3]
            assert copy.n=="Enqueue@aclnnInplaceCopy" and copy.inside(scope) and norm.a>=scope.b
            assert norm.n=="Enqueue@aclnnLinalgVectorNorm"
            def aten(name,child):
                return one(x for x in t.b["aten"] if x.n==name and x.inside(scope) and child.inside(x))
            m=aten("aten::mul_",q)
            c=aten("aten::copy_",copy)
            u=one(x for x in t.b["aten"] if x.n=="aten::unflatten_dense_tensors" and
                  x.inside(scope) and m.b<=x.a<x.b<=c.a)
            assert [z for z in t.queue if z.inside(c)]==[copy]
            service=t.pops[copy.key]
            api=one(x for x in t.api.values() if t.parents[x.key]==copy.key)
            assert api.n=="AscendCL@aclnnInplaceCopy" and not t.by_q[copy.key]
            first=one(t.by_q[norm.key])
            idx=hw.index(mul)
            assert first==hw[idx+1] and first.n.startswith("aclnnLinalgVectorNorm_")
            # Positive control. A later scalar copy from the norm loop does reach SDMA.
            at=next(i for i in range(idx+2,len(hw)) if hw[i].n=="MEMCPY_ASYNC")
            small=hw[at]
            sq,sp,sa=t.link(small)
            assert at==idx+3 and sq.n==copy.n and t.hw[small][2:]==(4,"device to device")
            assert any(x.n=="AscendCL@aclrtMemcpyAsync" and t.parents[x.key]==sq.key for x in t.api.values())
            adam=one(x for x in hw if x.n=="ApplyAdamW1")
            clip=hw[idx+1:hw.index(adam)]
            norm_n=sum(x.n.startswith("aclnnLinalgVectorNorm_") for x in clip)
            scaled=sum(x.n.startswith("aclnnInplaceMul_") for x in clip)
            copies=[x for x in clip if x.n=="MEMCPY_ASYNC"]
            assert all(t.hw[x][2:]==(4,"device to device") for x in copies)
            assert norm_n==scaled==len(copies)==330
            rows.append(dict(run=run,device=d,step=step,arm=run[-1].upper(),producer=c.sid,stream=mul.sid,
                mul_task=mul.task,mul_connection=mul.key,mul_corr=q.key,mul_device_us=mul.dt/1000,
                mul_host_us=m.dt/1000,unflatten_us=u.dt/1000,copy_start_ns=c.a,copy_corr=copy.key,
                copy_conn=api.key,copy_host_us=c.dt/1000,prepare_us=(copy.a-c.a)/1000,
                enqueue_us=copy.dt/1000,signed_queue_us=(service.a-copy.b)/1000,
                consumer_us=service.dt/1000,api_us=api.dt/1000,copy_tasks=len(t.by_q[copy.key]),
                lead_to_mul_end_us=(mul.b-service.b)/1000,norm_corr=norm.key,norm_task=first.task,
                norm_gap_us=(first.a-mul.b)/1000,norm_launch_lead_us=(first.a-t.pops[norm.key].b)/1000,
                norm_n=norm_n,scalar_copies=len(copies),scalar_bytes=sum(t.hw[x][2] for x in copies),
                first_scalar_corr=sq.key,first_scalar_task=small.task,clip_muls=scaled,
                pre_adam_gap_us=(adam.a-mul.b-sum(x.dt for x in clip))/1000,
                scalar_device_us=sum(x.dt for x in copies)/1000))
        print(run,d,flush=True)
        del t,raw,groups
    assert len(rows)==24
    rows.sort(key=lambda r:(runs.index(r["run"]),r["device"],r["step"]))
    metrics=[]
    for arm in ("B","N"):
        for d in [6,7]:
            for key in rows[0]:
                if not key.endswith("_us"):
                    continue
                x=sorted(r[key] for r in rows if r["device"]==d and r["arm"]==arm)
                assert len(x)==6
                metrics.append(dict(arm=arm,device=d,metric=key,n=len(x),minimum=x[0],
                    median=round(median(x),5),p95=x[ceil(0.95*len(x))-1],maximum=x[-1]))
    table(base,"copy.csv",rows,check)
    table(base,"latency.csv",metrics,check)
    print("COPY_TRACE_OK",len(rows),"steps",len(metrics),"metrics")

if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=base.parent/"Qwen3-MoE-Infra67-firstnode")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    replay(args.source.resolve(),base,args.check)
