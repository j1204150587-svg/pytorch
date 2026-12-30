"""Check Q67 demand 2+3, including direct B->E and C->E. Requires numpy."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np

from common import ARMS, CKPT, check, code, demand, load, reuse, save, setup, train


def activation(name, log):
    d,r,i = ARMS[code(name)]
    e = demand(code(name))
    marker = r"NPU_STAGE_HIT device=(\d+) bytes=(\d+) mod512=(\d+) free=(\d+) slot=(-?\d+)"
    stage = re.findall(marker,log)
    check(log.count("NPU_STAGE_HIT ")==len(stage)==5*r and
          all((dev,n,offset,slot)==("1","3009491280","336","1") and int(free)>=512<<20
              for dev,n,offset,free,slot in stage),
          (name,"staging",stage))
    counts = [json.loads(x) for x in re.findall(r"NPU_CKPT_SIDE (\{[^{}]+\})",log)]
    check(len(counts)==log.count("NPU_CKPT_SIDE ")==2 and {x["rank"] for x in counts}=={"0","1"},
          (name,"checkpoint audit",counts))
    expected = {k:140*d for k in ("ready","replay","joined","bound_mark")}
    expected.update(input_record=700*d,unpack_record=8400*d,progress_record=0,progress_wait=0)
    skip = 140*reuse(code(name))
    expected.update({"integer_"+k:i*value for k,value in
                     dict(frames=140,calls=560,input=280,join=280,ready=420,wait=280-skip,reuse=skip,
                          fallback=0,rebind_fallback=0,unexpected=0).items()})
    expected.update({"integer_op_aten."+op:140*i for op in
                     ("arange.default","empty_like.default","floor_divide.default","scatter_.src")})
    expected.update(integer_demand_activated=140*e,integer_demand_inactive=0,integer_demand_fallback=0)
    for x in sorted(counts,key=lambda z:z["rank"]):
        rank = int(x["rank"])
        check(x["enabled"]==bool(d) and x["file"].endswith("/"+CKPT),(name,"overlay",x))
        check(x.get("bound_ready",0)+x.get("bound_wait",0)==139*d,(name,"bound",x))
        for k,value in expected.items():
            actual = x.get(k,0)
            # E cannot observe every early producer. Still require at least
            # one distinct readiness record per frame and all handoffs.
            ok = 140<=actual<=value if k=="integer_ready" and e else actual==value
            check(type(actual) is int and ok,(name,rank,k,actual,value))
        visits = x.get("integer_visits",0)
        check(type(visits) is int and (visits>=560 if i else visits==0),(name,rank,"visits",visits))
        check(all(not v or k in expected for k,v in x.items() if k.startswith("integer_op_")),
              (name,rank,"unexpected integer operation",x))
        yield dict(run=name,device=rank+6,stage_hits=len(stage)*rank,bound_ready=x.get("bound_ready",0),
                   bound_wait=x.get("bound_wait",0),**{k:x.get(k,0) for k in expected},integer_visits=visits)


def visit_checks(hits):
    rows = []
    for device in (6,7):
        by = {x["run"]:x for x in hits if x["device"]==device}
        for e in (n for n in by if code(n)=="e"):
            controls = [n for n in by if code(n)=="c"]
            check(controls,(e,device,"need a C control for integer_visits"))
            for c in controls:
                a,b = by[c],by[e]
                before,after = a["integer_visits"],b["integer_visits"]
                check(after<before,(c,e,device,"visits did not decrease",before,after))
                rows.append(dict(control=c,candidate=e,device=device,visits_c=before,visits_e=after,
                                 fewer_visits=before-after,reduction_pct=100*(before-after)/before,
                                 ready_c=a["integer_ready"],ready_e=b["integer_ready"]))
    return rows


def compare(root,control,other,rank):
    paths = [root/n/f"rank00{rank}" for n in (control,other)]
    a,b = [load(p/"metrics.json") for p in paths]
    tag = f"{control}-{other}"
    loss = max(abs(x-y) for x,y in zip(a["loss_audit"],b["loss_audit"]))
    check(loss<=.001,(tag,rank,"loss",loss))
    hashes = {k:r["updated_fp32_sha256"]==b["update_audit"][k]["updated_fp32_sha256"]
              for k,r in a["update_audit"].items()}
    detail = {}
    groups = dict(logits=5,grad=14,updated=7,dense=3,lookup=3)
    with np.load(paths[0]/"samples.npz",allow_pickle=False) as left, np.load(paths[1]/"samples.npz",allow_pickle=False) as right:
        check(set(left.files)==set(right.files) and len(left.files)==len(right.files)==32 and
              Counter(k.split("_")[0] for k in left.files)==groups,(tag,"samples"))
        for k in left.files:
            x,y = (v[k].astype(np.float64) for v in (left,right))
            check(x.size and x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),(tag,k))
            err = float(np.linalg.norm(x-y)/max(float(np.linalg.norm(x)),1e-20))
            check(err<=(.01 if k.startswith("logits_") else .03),(tag,rank,k,err))
            detail[k] = dict(rel_l2=err,max_abs=float(abs(x-y).max()),n=x.size)
    maxima = {g:max(v["rel_l2"] for k,v in detail.items() if k.startswith(g+"_")) for g in groups}
    check(len(b["batch_ms"])==5 and all(0<x<math.inf for x in b["batch_ms"]),(tag,rank,"batch"))
    return dict(pair=tag,device=rank+6,loss_max_abs=loss,**maxima,
                hash_diff=" ".join(k for k,v in hashes.items() if not v)),dict(
                reference=control,loss_max_abs=loss,maxima=maxima,hash_equal=hashes,detail=detail)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,default=Path("validation_out"))
    p.add_argument("--runs",nargs="+",default=["vb","vc","ve"])
    args = p.parse_args()
    root,out,names = args.root,args.out,args.runs
    check(len(names)==len(set(names))>=2,names)
    v = setup(root)
    summary,refs,hits,results,rows = {},{},[],{},[]
    for name in names:
        log,runner = train(root,name,False,refs)
        hits.extend(activation(name,log))
        summary[name] = dict(**v.summarize(root/name,require_exclusive=True),runner=runner)
    save(out/"ov_hits.csv",hits)
    visits = visit_checks(hits)
    if visits:
        save(out/"ov_visits.csv",visits)
    anchor = next((n for n in ("va1","va","vb","vc") if n in names),names[0])
    pairs = [(anchor,x) for x in names]
    for a,b in (("vb","vc"),("vb","ve"),("vc","ve"),("va1","ve"),("va","ve")):
        if a in names and b in names and (a,b) not in pairs:
            pairs.append((a,b))
    for a,b in pairs:
        result = results[f"{a}-{b}"] = {}
        for rank in (0,1):
            row,detail = compare(root,a,b,rank)
            rows.append(row)
            result[f"rank00{rank}"] = detail
            print(row,flush=True)
    save(out/"ov_numeric.csv",rows)
    (out/"ov_audit.json").write_text(json.dumps(dict(runs=summary,checks=results,hits=hits,visits=visits),
                                               indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("PASS 2+3",names,"hits",len(hits),"rank comparisons",len(rows))


if __name__=="__main__":
    main()
