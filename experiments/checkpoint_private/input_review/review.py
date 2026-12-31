"""Independent audit using 32 phase JSONs and the predeclared two-rank batch attribution gate."""
import argparse
import csv
import hashlib
import io
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ("batch", "shape", "h2d", "zero", "lookup", "forward", "backward", "dense_step", "table_step")
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def require(b, msg):
    if not b:
        raise ValueError(msg)
def close(x, y):
    require(abs(float(x) - float(y)) < 1e-9, (x, y))
def average(xs):
    return st.mean(xs)
def csv_bytes(rows):
    w = io.StringIO(newline="")
    writer = csv.DictWriter(w, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return w.getvalue().encode()
def save(out, check, data):
    if check:
        require((ROOT/out).read_bytes()==data, out)
    else:
        with (ROOT/out).open("xb") as f:
            f.write(data)
def main(root, check):
    source = only = old = root
    files = []
    for name, pin in [
        ("scratch.sha256","e6ff20721e2aec5b019f3bd7dbbdd268a44495d857b1f902ceda5f44b43a14b2"),
        ("protocol.sha256","15d0f4a9d93a6b043dfc1da394ce12e6514c023adf952e163de1e1c6f89f8a0a")]:
        p=source/name
        require(digest(p)==pin,p)
        files.append(p)
        for line in p.read_text("utf8").splitlines():
            h,path=line.split("  ",1)
            if path in ("run.sh","affinity.sh","obs/observe.py","obs/sitecustomize.py","overlay/sitecustomize.py",
                        "watch.py","verify.py","launch.sh","batch_addr.sh","compare.py"):
                require(digest(old/path)==h,path)
                files.append(old/path)
    require(len(files)==12,files)
    require(digest(old/"frozen.sha256")=="9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420","frozen")
    require(digest(old/"workload/train.py")=="dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc","workload")
    files.extend([old/"frozen.sha256", old/"workload/train.py",source/"confirm/plan.md",source/"confirm/paired_summary_sc.py"])
    tables={}
    for f in sorted(only.glob("paired_bp_*.csv")):
        files.append(f)
        with f.open(encoding="utf-8-sig",newline="") as stream:
            tables[f.stem[len("paired_bp_"):]]=list(csv.DictReader(stream))
    require(len(tables)==9,"nine original tables")
    legs=[x for x in tables["legs"] if x["mode"]=="phase"]
    require(len(legs)==16 and "".join(x["arm"] for x in legs)=="aabbaabb"+"bppbbppb","arm order")
    require([x["block"] for x in legs]==[x for block in ("phase_aa","phase_bb","phase_aa2","phase_bb2","phase1","phase2","phase3","phase4") for x in [block]*2],"block order")
    for x in legs:
        require(x["arm"]==x["leg"][-1] and int(x["private"])==int(x["arm"]=="p"),x)
    rows={(r["run"],int(r["device"])):r for r in tables["phase"]}
    health={(r["run"],6+int(r["rank"])):r for r in tables["health"]}
    require(len(rows)==32,"phase rows")
    ranks={}
    per_process=[]
    skew_rows=[]
    for x in legs:
        n=x["leg"]
        for d in (6,7):
            name=only/n/f"rank00{d-6}"/"phases.json"
            files.append(name)
            j=json.loads(name.read_bytes())
            require(j["rank"]==d-6 and j["warmup"]==10 and j["steps"]==len(j["records"])==60 and not j["skipped"] and j["mode"]=="phase",name)
            warm=j["records"][:10]
            R=ranks[n,d]=j["records"][10:]
            for r in R:
                require(all(r[k]>=0 for k in FIELDS),n)
                close(sum(r[k] for k in FIELDS),(r["end_ns"]-r["begin_ns"])/1e6)
            require(all(a["end_ns"]<=b["begin_ns"] for a,b in zip(R,R[1:])),n)
            for k in FIELDS:
                close(average(r[k] for r in R),rows[n,d][k])
            h=health[n,d]
            require(int(h["n"])>=30 and not(int(h["faults"])>=50 and int(h["read_bytes"])>=1048576),h)
            v=[r["batch"] for r in R]
            per_process.append(dict(run=n,device=d,first_ever_ms=warm[0]["batch"],warm2_ms=warm[1]["batch"],
                warm3_10_ms=average(t["batch"] for t in warm[2:]),first_steady_ms=v[0],mean_ms=average(v),
                median_ms=st.median(v),stdev_ms=st.stdev(v),min_ms=min(v),max_ms=max(v),
                shape_ms=rows[n,d]["shape"],h2d_ms=rows[n,d]["h2d"],lookup_ms=rows[n,d]["lookup"],
                health_n=h["n"],majfaults=h["faults"],read_bytes=h["read_bytes"],D=h["D"]))
        def diffs(fields):
            return [(y["begin_ns"]-z["begin_ns"])/1e6+sum(y[k]-z[k] for k in fields)
                    for z,y in zip(ranks[n,6],ranks[n,7])]
        starts=diffs(())
        before=diffs(FIELDS[:4])
        after=diffs(FIELDS[:5])
        skew_rows.append(dict(run=n,arm=x["arm"],start_7_minus_6_ms=average(starts),
                   batch_end_7_minus_6_ms=average(diffs(FIELDS[:1])),
                   lookup_in_7_minus_6_ms=average(before),lookup_out_7_minus_6_ms=average(after),
                   lookup_in_median_ms=st.median(before),lookup_out_median_ms=st.median(after),
                   rank7_later_steps=sum(t>0 for t in before),steps=len(before)))
    pair_rows=[]
    summary=[]
    byrun={(r["run"],r["device"]):r for r in per_process}
    for d in (6,7):
        controls={a:[byrun[r["leg"],d]["mean_ms"] for r in legs[:8] if r["arm"]==a] for a in "ab"}
        limit=min(max(v)-min(v) for v in controls.values())
        deltas=[]
        for i in range(4):
            pair=legs[8+2*i:10+2*i]
            b,p=[next(x["leg"] for x in pair if x["arm"]==a) for a in "bp"]
            D=[x["batch"]-y["batch"] for x,y in zip(ranks[b,d],ranks[p,d])]
            H=[(x["forward"]+x["backward"])-(y["forward"]+y["backward"]) for x,y in zip(ranks[b,d],ranks[p,d])]
            deltas.append(average(D))
            rec,=[r for r in tables["phase_pairs"] if r["stage"]=="batch" and int(r["device"])==d and int(r["block"])==i+1]
            require(rec["before"]==b and rec["after"]==p and rec["forward"]==str(i%2==0),rec)
            close(rec["limit"],limit)
            close(rec["saving"],average(D))
            pair_rows.append(dict(device=d,pair=i+1,order="BP" if i%2==0 else "PB",B=b,P=p,
                      pre_forward_B_minus_P_ms=byrun[b,d]["first_ever_ms"]-byrun[p,d]["first_ever_ms"],
                      batch_mean_ms=average(D),batch_median_ms=st.median(D),batch_stdev_ms=st.stdev(D),
                      batch_min_ms=min(D),batch_max_ms=max(D),batch_positive=sum(v>0 for v in D),
                      **{"batch_"+str(q+11)+"_"+str(q+20)+"_ms":average(D[q:q+10]) for q in range(0,50,10)},
                      forward_backward_mean_ms=average(H),forward_backward_median_ms=st.median(H),
                      forward_backward_positive=sum(v>0 for v in H),steps=len(D)))
        f=average(deltas[0::2])
        r=average(deltas[1::2])
        a=average(deltas)
        row=dict(device=d,aa_range_ms=max(controls["a"])-min(controls["a"]),bb_range_ms=max(controls["b"])-min(controls["b"]),
                limit=limit,forward_ms=f,reverse_ms=r,saving=a,within=max(f,r,a)<=limit)
        rec,=[x for x in tables["attribution"] if x["stage"]=="batch" and int(x["device"])==d]
        for k in ("limit","forward_ms","reverse_ms","saving"):
            close(rec[k],row[k])
        require(rec["within"]==str(row["within"]),rec)
        summary.append(row)
    require([x["within"] for x in summary]==[True,False] and summary[1]["forward_ms"]>summary[1]["limit"]>max(summary[1]["reverse_ms"],summary[1]["saving"]),summary)
    result,=tables["summary"]
    require(result["verdict"]=="input_confounded" and result["direction_review"]=="device7_forward",result)
    require(len(files)==57 and len(set(files))==57,len(files))
    outputs={"processes.csv":per_process,"pairs.csv":pair_rows,"rank_skew.csv":skew_rows,"gate.csv":summary}
    for key,tab in outputs.items():
        save(key,check,csv_bytes(tab))
    pinned={}
    for line in (ROOT/"inputs.sha256").read_text("utf8").splitlines():
        sha, path=line.split("  ",1)
        parts=Path(path).parts
        here=root.joinpath(*parts[2 if parts[1] in ("phase_only","evidence") else 1:])
        require(here not in pinned,here)
        pinned[here]=sha
    require({p:digest(p) for p in files}==pinned,"historical and current evidence differ")
    print("PHASE_REVIEW_OK",len(files),"sources, 1600 timed rank steps")
    print("Forward + backward shorter in",sum(x["forward_backward_positive"] for x in pair_rows),"of 400 matched indices across cards")
    print(summary)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT.parent/"evidence")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    main(args.root,args.check)
