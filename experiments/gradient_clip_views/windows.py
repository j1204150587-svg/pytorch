"""Match observed view order to separately acquired Level2 kernel lengths.
All durations in integer ns, indexed by physical card, without cross-card clock alignment.
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
from pathlib import Path
import sys
from types import SimpleNamespace

def load(file):
    with file.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def save(path,rows,check):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    if check:
        assert path.read_bytes()==buf.getvalue().encode()
    else:
        with path.open("xb") as f:
            f.write(buf.getvalue().encode())

def analyze(folder,base,check):
    sys.path.insert(0,str(folder/"l2"))
    src=folder/"l2/ingest.py"
    assert sha256(src.read_bytes()).hexdigest()=="a37896dce268d68713ef31d3da57cd39b0a3981b1b31e11d45c17ccb7a9b576a"
    from ingest import sources, csvrows, ns, one, STEPS
    args=SimpleNamespace(archive=folder/"preview.tgz",manifest=folder/"refs/traces.sha256",
        archive_sha256="5ace52dcf64a94d998c8b9c63046791fe48741805d83920fd5c34095994d3a50",
        manifest_sha256="b8edf02ff04c7e9b5edd3d0148d3e918aaa0529c77d2747a289c31ba5e0321b8")
    runs=["db","dn","d2n","d2b"]
    views={}
    mapped=[]
    for n in ["obs1","obs2"]:
        rows=load(base/n/"views.csv")
        assert len(rows)==3300
        for d in [6,7]:
            for s in range(1,6):
                v=[tuple(int(r[k]) for k in ("index","offset_B","length_B","local_B")) for r in rows
                   if int(r["step"])==s and int(r["device"])==d]
                assert len(v)==330 and views.setdefault(d,v)==v
    for left,right in zip(views[6],views[7]):
        i,start,count,b6=left
        assert left[:3]==right[:3] and b6+right[3]==count
        mapped.append(dict(index=i,offset_B=start,length_B=count,card6_B=b6,card7_B=right[3]))
    assert sum(r["length_B"] for r in mapped)==12037965120
    def start(x):
        return ns(x["Start Time(us)"])
    def dt(x):
        return ns(x["Duration(us)"])
    def end(x):
        return start(x)+dt(x)
    times={}
    for run,d,raw,_ in sources(args,defaultdict(list),runs):
        records=list(csvrows(raw["kernel_details.csv"]))
        for s in STEPS:
            entries=sorted((x for x in records if int(x["Step Id"])+1==s),key=start)
            assert all(int(x["Device_id"])==d for x in entries)
            main=[x for x in entries if x["Stream ID"]=="47"]
            adam=one(x for x in main if x["Name"]=="ApplyAdamW1")
            pos=main.index(adam)
            cast=main[pos+1]
            assert cast["Type"]=="Cast" and cast["Input Shapes"]=='"1504745640"' and cast["Output Data Types"]=="DT_BF16"
            gather=one(x for x in entries if x["Name"].startswith("hcom_allGather"))
            scale=one(x for x in main if x["Name"].startswith("aclnnInplaceMuls_") and x["Input Shapes"]=='"3009491280;"')
            clip=main[pos-330:pos]
            norms=[x for x in main[main.index(scale)+1:pos-330] if x["Type"]=="LpNormV2"]
            assert len(norms)==len(clip)==330
            for a,b,r in zip(norms,clip,mapped):
                count=r["length_B"]//4
                assert a["Input Shapes"]==f'"{count}"' and a["Input Data Types"]=="FLOAT"
                assert b["Name"].startswith("aclnnInplaceMul_") and b["Input Shapes"]==f'"{count};"'
                assert b["Input Data Types"]=="FLOAT;FLOAT" and b["Output Shapes"]==f'"{count}"'
            idx=max(i for i,_,_,local in views[d] if local)
            assert end(clip[idx])<=end(clip[-1])<=start(adam) and end(adam)<=start(cast) and end(cast)<=start(gather)
            after=[x for x in main[pos+2:] if start(x)<start(gather)]
            assert len(after)==d-6
            times[run,d,s]=dict(run=run,arm=run[-1].upper(),device=d,step=s,first_task=clip[0]["Task ID"],
                last_local=idx,last_local_task=clip[idx]["Task ID"],last_task=clip[-1]["Task ID"],adam_task=adam["Task ID"],
                cast_task=cast["Task ID"],gather_name=gather["Name"],
                remaining=329-idx,tail_ns=end(clip[-1])-end(clip[idx]),adam_start_gap_ns=start(adam)-end(clip[-1]),
                norm_span_ns=start(clip[0])-end(scale),norm_sum_ns=sum(dt(x) for x in norms),
                clip_span_ns=start(adam)-start(clip[0]),clip_sum_ns=sum(dt(x) for x in clip),
                adam_ns=dt(adam),cast_ns=dt(cast),next_kernel=after[0]["Name"] if after else "",
                post_cast_ns=start(gather)-end(cast),gather_ns=dt(gather),cast_to_gather_end_ns=end(gather)-end(cast))
    pairs=[]
    for run in runs:
        for s in STEPS:
            x,y=[times[run,d,s] for d in (6,7)]
            pairs.append(dict(run=run,arm=run[-1].upper(),step=s,card6_ns=x["tail_ns"],card7_ns=y["tail_ns"],
                     shared_min_ns=min(x["tail_ns"],y["tail_ns"]),
                     gather_duration6_minus7_ns=x["gather_ns"]-y["gather_ns"],
                     post_cast7_minus6_ns=y["post_cast_ns"]-x["post_cast_ns"],
                     full_duration6_minus7_ns=x["cast_to_gather_end_ns"]-y["cast_to_gather_end_ns"]))
    save(base/"map.csv",mapped,check)
    save(base/"timing.csv",[times[k] for k in sorted(times)],check)
    save(base/"pairs.csv",pairs,check)
    print("VIEW_WINDOWS_OK",len(mapped),len(times),len(pairs))

if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=base.parent/"Qwen3-MoE-Infra67-firstnode")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    analyze(a.source.resolve(),base,a.check)
