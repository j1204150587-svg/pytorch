"""Attribute AllGather duration changes to the same-device primary stream.
Usage from the fence results folder:
    python -B traces/dma.py evidence traces.tgz trace_check
"""
from pathlib import Path
import sys
from collections import defaultdict
import csv
from hashlib import sha256
from statistics import mean
import transport as tp


def save(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


root,archive,out=map(Path,sys.argv[1:4])
s={(r["run"],int(r["device"])-6,int(r["step"])):r for r in csv.DictReader((out/"fence_steps.csv").open())}
data={}
hashes={r['file']:r['sha256'] for r in csv.DictReader((out/"fence_inputs.csv").open())}
for path,raw in tp.sources(root,archive,['db','df']):
    run,name=path.split('/')[:2]
    rank=tp.RANKS.index(name)
    assert hashes[path]==sha256(raw).hexdigest()
    data[run,rank]=tp.parse(raw,rank,dict(run=run))
    print("verified",run,rank,flush=True)
    del raw
rows=[]
for run in ['db','df']:
    for step in tp.STEPS:
        pair=[data[run,i][step] for i in (0,1)]
        for a,ch in pair:
            assert not a['mismatch'] and len(ch)==29,a
        for j in range(tp.N):
            r=tp.pair(dict(run=run),pair[0],pair[1],j)
            for i in (0,1):
                v=s[run,i,step]
                assert int(v["ag_conn"])==r["connection"+str(i)]
                for k in ("local","link","wait","sub"):
                    field=k+str(i)
                    a=r[field+"_ns"]
                    b=a+round(r[field+"_us"]*1000)
                    hit=sum(max(0,min(b,int(v[w+"_ns"])+round(float(v[w+"_ms"])*1e6))-max(a,int(v[w+"_ns"])))
                            for w in ("w1","w2"))
                    r[field+"_joint_us"]=hit/1000
            rows.append(r)
save(out/"segments.csv",rows)
summary=[]
for run in ["db","df"]:
    for i in (0,1):
        group=[t for t in rows if t["run"]==run]
        ag=mean(data[run,i][step][0]["span_ms"] for step in tp.STEPS)
        t=dict(run=run,device=i+6,segments=len(group),mean_ag_ms=ag)
        for k in ("local","link","wait","sub"):
            for suffix in ("","_joint"):
                t[k+suffix+"_ms"]=sum(x[k+str(i)+suffix+"_us"] for x in group)/3000
        t["unassigned_ms"]=ag-sum(t[k+"_ms"] for k in ("local","link","wait"))
        t["first_link_ms"]=mean(x["link"+str(i)+"_us"] for x in group if x["chunk"]==1)/1000
        t["first_local_ms"]=mean(x["local"+str(i)+"_us"] for x in group if x["chunk"]==1)/1000
        print(t)
        summary.append(t)
save(out/"segment_totals.csv",summary)
