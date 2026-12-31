"""Normalize the forward placement and full-step Level2 resource counters.
PMU work is not wall time. This code does not infer causation, bandwidth or clock from a ratio.
"""
from hashlib import sha256
from math import isfinite,ceil
from statistics import median
from pathlib import Path
from collections import defaultdict
import csv
import sys
import tarfile
import argparse
import io
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
L2=ROOT/"l2"/"replay"
sys.path.insert(0,str(ROOT/"l2"))
from ingest import sources,ns,csvrows
def table(name):
    with (L2/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def save(name,rows,check):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p=ROOT/name
    if check:
        assert p.read_bytes()==buf.getvalue().encode()
    else:
        with p.open("xb") as f:
            f.write(buf.getvalue().encode())

def calc(check):
    manifest=(L2/"results.sha256").read_bytes()
    assert sha256(manifest).hexdigest()=="3e824bd4d725f5db0a95bda166b76ebb3ab13ddfa24fc90df8049f0db198d4b3"
    for line in manifest.decode().splitlines():
        h,f=line.split("  ",1)
        assert sha256((L2/f).read_bytes()).hexdigest()==h
    pins=SimpleNamespace(archive=ROOT/"preview.tgz",manifest=ROOT/"refs/traces.sha256",self_test=False,
             archive_sha256="dc71b6b88a35e653d45d1b2f2b767ddb565a5156f836d0186d9b3f34f9c4bda0",
             manifest_sha256="1c8107d09996d635f12fd8ccde6cd68ff4dc99f9f9440b9db43b2b6b5de5e7e4")
    stats=defaultdict(lambda:defaultdict(float))
    roles={}
    links=table("links.csv")
    for x in links:
        key=x["run"],int(x["device"]),int(x["step"]),int(x["stream"]),int(x["task"]),int(x["start_ns"])
        assert key not in roles
        roles[key]=x["role"]
    cases={}
    for run,d,raw,_ in sources(pins,defaultdict(list)):
        count=0
        for row in csvrows(raw["kernel_details.csv"]):
            if row["Name"].startswith("hcom_"):
                continue
            count+=1
            s=int(row["Step Id"])+1
            key=(run,d,s,int(row["Stream ID"]),int(row["Task ID"]),ns(row["Start Time(us)"]))
            role=roles.pop(key,None)
            def num(label):
                x=row[label]
                if x in ("","N/A"):
                    return 0.
                val=float(x)
                assert isfinite(val) and val>=0
                return val
            metrics={"kernels":1,"duration_sum_ms":num("Duration(us)")/1000}
            for kind,n,ports in (("aiv",40,("mte2","mte3","vec","scalar")),("aic",20,("mte1","mte2","mac","scalar","fixpipe"))):
                cap=num(kind+"_total_cycles")/(1650*1000*n)
                metrics[kind+"_active_ms"]=cap
                for p in ports:
                    metrics[kind+"_"+p+"_ms"]=cap*num(kind+"_"+p+"_ratio")
            for tag in ("step",role):
                if tag:
                    item=stats[run,d,s,tag]
                    for k,v in metrics.items():
                        item[k]+=v
        cases[run,d]=count
    assert len(cases)==8 and not roles
    rows=[]
    for (run,d,s,tag),v in sorted(stats.items()):
        assert (v["kernels"]>12000 if tag=="step" else v["kernels"]==28)
        rows.append(dict(run=run,device=d,step=s,role=tag,**{k:round(vv,6) for k,vv in v.items()}))
    deltas=[]
    for order,b,p in [("BP","db","dp"),("PB","d2b","d2p")]:
        for d in [6,7]:
            for tag in sorted({key[-1] for key in stats}):
                diffs={k:round(sum(stats[p,d,i,tag][k]-stats[b,d,i,tag][k] for i in (4,5,6))/3,6)
                      for k in stats[b,d,4,tag]}
                deltas.append(dict(order=order,device=d,role=tag,**diffs))
    latency=[]
    for run,d in sorted(cases):
        for role in ["primary","inverse","gather2"]:
            subset=[x for x in links if x["role"]==role and x["run"]==run and int(x["device"])==d]
            assert len(subset)==84
            for key in ("outer_prepare_us","inner_prepare_us","enqueue_us","signed_wait_us","service_us",
                    "consumer_to_api_us","api_us","dequeue_lead_us","hardware_us"):
                vals=sorted(float(x[key]) for x in subset if x[key])
                if vals:
                    latency.append(dict(run=run,device=d,role=role,metric=key,count=len(vals),minimum=vals[0],
                        p50=round(median(vals),5),p95=vals[ceil(len(vals)*.95)-1],p99=vals[ceil(len(vals)*.99)-1],maximum=vals[-1]))
    save("counters.csv",rows,check)
    save("counter_delta.csv",deltas,check)
    save("dispatch.csv",latency,check)
    print("PRIVATE_RESOURCES_OK",len(rows),len(deltas),len(latency))

if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    calc(p.parse_args().check)
