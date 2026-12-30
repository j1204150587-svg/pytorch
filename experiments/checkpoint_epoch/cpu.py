"""Independent paired measurements of main-thread CPU cost, no throughput claims."""
from pathlib import Path
import csv,json,hashlib,re,sys
from statistics import mean
from verify import device_summary

out=Path(sys.argv[1]) if len(sys.argv)>1 else Path("scpmu")
out.mkdir(parents=True,exist_ok=True)
def write(name,items):
    with (out/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        w.writeheader();w.writerows(items)
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sub(a,b):
    d={k:b[k]-a[k] for k in a}
    assert d['running']>0 and .995<=d['running']/d['enabled']<=1 and d['inst']>0 and d['cycles']>0
    return dict(wall_ms=d['mono']/1e6,cpu_ms=d['cpu']/1e6,cycles=d['cycles'],inst=d['inst'],
                ipc=d['inst']/d['cycles'],front=d['front'],back=d['back'],l1i=d['l1i'],l1d=d['l1d'],
                l1i_mpki=1000*d['l1i']/d['inst'],l1d_mpki=1000*d['l1d']/d['inst'],
                front_pct=100*d['front']/d['cycles'],back_pct=100*d['back']/d['cycles'],
                voluntary=d['voluntary'],involuntary=d['involuntary'],switched=int(a["core"]!=b["core"]),
                running=d['running']/d['enabled'])
from validate import leg
identity={}
rows=[]
pinned={}
for filename in ("scratch.sha256","probe/pmu.sha256"):
    for line in Path(filename).read_text().splitlines():
        val,p=line.split("  ",1)
        pinned[p]=val
        if not p.endswith(".so"):assert sha(p)==val,p
ref={}
for n in ("m1s","m1t","m2t","m2s"):
    leg(n,"inspect",identity)
    d=device_summary(Path(n+".devices"))
    assert d['sampling_complete'] and not d['external_pids_sampled'],n
    assert Path(n+".exit").read_text().strip()=="0"
    log=Path(n+".log").read_text(errors="replace",encoding="utf8")
    for l in ["variant sc"+n[-1]+" 00000 mode inspect","DEMAND 0","SCRATCH_CONF 1","EPOCH_CONF "+str(int(n[-1]=='t')),
            "EVENT_REUSE 0 PROGRESS 0","CHECKPOINT_SIDE 1 AUDIT 0 INTEGRAL 0","ADDR_CONF INPUT 1 AUDIT 0"]:
        assert log.splitlines().count(l)==1,(n,l)
    assert pinned["overlay/checkpoint_scratch.py"] in log
    assert pinned["variant-sc"+n[-1]+".sh"] in log
    assert log.count("SCRATCH_COUNTERS")==2
    for i in (0,1):
        p=Path(n)/f"rank00{i}"
        r,m,v=[load(p/(f+".json")) for f in ("runtime","metrics","pmu")]
        assert not m["profiled"] and not m["skipped_steps"] and m["global_steps"]==5
        assert list(r["libtorch_npu"].values())==[pinned["addr_pkg/torch_npu/lib/libtorch_npu.so"]]
        checks=(r["switches"],m["step_shapes"],m["last_loss"],load(p/"deepspeed.json"))
        assert ref.setdefault(i,checks)==checks
        assert v["warm"]==2 and len(v["steps"])==5 and v["scratch"]=="1" and v["epoch"]==str(int(n[-1]=='t')) and v["side"]=="1" and v["rank"]==i
        for j,s in enumerate(v["steps"][2:],3):
            for span,start,end in (("forward","251","258"),("backward","258","263"),("both","251","263")):
                a,b=[dict(zip(v["columns"],s[k])) for k in (start,end)]
                rows.append(dict(run=n,device=i+6,step=j,span=span,**sub(a,b)))
write("cpu_detail.csv",rows)
pairs=[]
for order in (1,2):
    for dev in (6,7):
        for span in ("forward","backward","both"):
            group=dict(order=order,device=dev,span=span)
            for key in list(rows[0])[4:]:
                before,after=[mean(r[key] for r in rows if r["device"]==dev and r["span"]==span
                                   and r["run"]==f"m{order}{v}") for v in ("s","t")]
                group[key+"_s"]=before
                group[key+"_t"]=after
                if key in ("cpu_ms","wall_ms","inst","cycles","l1i","l1d","front","back"):
                    group[key+"_saving_pct"]=100*(1-after/before)
            pairs.append(group)
            print(order,dev,span,*(round(group[k],3) for k in ("cpu_ms_s","cpu_ms_t","cpu_ms_saving_pct","inst_saving_pct")))
write("cpu_pairs.csv",pairs)
