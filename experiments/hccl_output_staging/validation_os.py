"""Read original 2+3 numerical audits and unprofiled or Level2 screening runs."""
import sys
import json
import csv
import re
from pathlib import Path
from statistics import mean
import compare as c
from verify import check

ARM = {"a":(0,0,0),"b":(1,1,0),"j":(1,1,1),"r":(0,1,0),"t":(0,1,1)}
c.ELF="75b88c4c68898c5db6644b0cceb84e3e6f09c5275ba1fe09098360ad597a197f"
for k in ARM:
    c.NAMES["os"+k]="os"+k
    c.ARMS["os"+k]="00000"

def leg(name,k,mode,ref):
    d,r,j=ARM[k]
    n=int(mode=="audit")
    data=c.read_run(Path('.'),name,"os"+k,mode,ref)
    log=Path(name+".log").read_text(encoding="utf8",errors="replace")
    for marker in ["POLICY default default 0 6,7",f"OUTPUT_CONF {j}",f"ADDR_CONF INPUT {r} AUDIT {n}",
                   f"CHECKPOINT_SIDE {d} AUDIT {n} INTEGRAL 0","DEMAND 0","EVENT_REUSE 0 PROGRESS 0",
                   c.ELF+"  slot_pkg/torch_npu/lib/libtorch_npu.so"]:
        check(marker in log,(name,marker))
    check(re.search(r"^7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a  (?:/[^ \r\n]*/)?overlay/checkpoint_demand\.py$",log,re.M),name)
    if not n:
        check(not any(m in log for m in ("NPU_OUTPUT_","NPU_STAGE_HIT","NPU_CKPT_SIDE {")),name)
    return data,log

def audit(pairs):
    # Each pair X->Y uses vx1, vx2, vy. Never mix raw data from different root directories.
    sys.path.insert(0,str(Path("validation").resolve()))
    from audit import activation,compare
    from common import ARMS
    import audit as audit_lib
    ARMS.update({k:(d,r,0) for k,(d,r,j) in ARM.items()})
    audit_lib.code=lambda name:name[1]
    ref={}
    out=dict(legs={},numeric={},hits={},elf=c.ELF,pairs=pairs)
    rows=[]
    for pair in pairs:
        check(pair in ("bj","rt","at","aj"),pair)
        x,y=pair
        names=["v"+x+"1","v"+x+"2","v"+y]
        for name in names:
            if name in out["legs"]:continue
            k=name[1]
            data,log=leg(name,k,"audit",ref)
            hits=list(activation(name,log))
            moves=re.findall(r"NPU_OUTPUT_HIT device=(\d+) bytes=(\d+) shift=(\d+) free=(\d+) largest=(\d+) slot=(\d+)",log)
            check(len(moves)==log.count("NPU_OUTPUT_HIT")==ARM[k][2]*5,(name,moves))
            check("NPU_OUTPUT_FALLBACK" not in log,(name,"memory fallback"))
            for device,size,shift,free,largest,slot in moves:
                check((device,size,shift,slot)==("0","3009491280","64","0") and int(free)>=512<<20 and
                      (int(free)>=6018983136+(1<<30) or int(largest)>=6018983136), (name,moves))
            for row in hits:
                row["out_hits"]=len(moves) if row["device"]==6 else 0
            out["hits"][name]=hits
            out["legs"][name]=data
            print(name,hits,flush=True)
        for a,b in [(names[0],names[1]),(names[0],names[2]),(names[1],names[2])]:
            if a+"-"+b in out["numeric"]:continue
            result=out["numeric"][a+"-"+b]={}
            for i in (0,1):
                item,raw=compare(Path('.'),a,b,i)
                rows.append(item)
                result[str(i)]=raw
    print(rows)
    c.write_csv(Path('numeric_os.csv'),rows)
    c.write_csv(Path('hits_os.csv'),[h for items in out['hits'].values() for h in items])
    Path('audit_os.json').write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("AUDIT_PASS",pairs)

def short():
    ref={}
    times={}
    for name in ("s1b","s1j","s2j","s2b"):
        data,_=leg(name,name[-1],"short",ref)
        times[name]=100*max(data["rank_seconds"])
    rows=[]
    for prefix in ("s1","s2"):
        x,y=times[prefix+"b"],times[prefix+"j"]
        rows.append(dict(order="BJ" if prefix=="s1" else "JB",b_ms=x,j_ms=y,
                         b_sps=2048000/x,j_sps=2048000/y,gain_pct=100*(x/y-1),dt_ms=x-y))
    c.write_csv(Path("short_os.csv"),rows)
    print(rows)
    print('control span (%)',100*(max(times['s1b'],times['s2b'])/min(times['s1b'],times['s2b'])-1))
    print('candidate span (%)',100*(max(times['s1j'],times['s2j'])/min(times['s1j'],times['s2j'])-1))
    if all(t['gain_pct']<0 for t in rows) and mean(t['gain_pct'] for t in rows)<-.2:
        raise SystemExit("short screen negative")

if __name__=="__main__":
    if sys.argv[1]=="audit":audit(sys.argv[2:] or ["bj"])
    elif sys.argv[1]=="level2":
        ref={}
        for n in ("db","dj"):leg(n,n[-1],"level2",ref)
    elif sys.argv[1]=="short":short()
    else:raise ValueError(sys.argv[1])
