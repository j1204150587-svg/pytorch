"""Read-only replay of two orders of the FIRSTNODE Level2 experiment. Python 3.11+."""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
from statistics import mean
import sys

sys.dont_write_bytecode = True
from ingest import DEVICES, STEPS, one, require, sha, sources
from timeline import check, process

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT = ("db", "dn", "d2n", "d2b")
HISTORICAL = ("cdb", "cds", "cd2s", "cd2b")
EVENTS = {"record_api":28, "wait_api":27, "record":28, "wait":27, "physical":55}
INVARIANT = ("non_event", "hostargs", "handle", "copies", "comm", "work")
COLUMNS = ("union_ms", "trace_union_ms", "pair_union_ms", "outside_pairs_ms", "main0_4_ms",
           "main0_22_ms", "main23_172_ms", "scatter_cover_ms", "matrix_overlap_ms",
           "old_collision_ms", "gate_ms", "phase_ms", "lead_ms")


def signatures(out, run, device):
    return {(x["step"], x["key"]): (x["n"], x["sha256"]) for x in out["signatures"]
            if x["device"] == device and x["run"] == run}


def mismatches(base, test):
    return [key for key in sorted(base.keys()|test.keys()) if base.get(key) != test.get(key)]


def compare(out, a, b, device, order, treatment):
    joint = dict(run=a+"/"+b, device=device)
    pair = dict(order=order, control=a, candidate=b, device=device)
    u, v = [signatures(out, r, device) for r in (a, b)]
    require(u and v, "missing signature", pair)
    differences = mismatches(u, v)
    for step, key in differences:
        check(out, dict(**joint,step=step), "mismatch "+key, v.get((step,key)),u.get((step,key)))
    out["checks"].append(dict(**pair, keys=len(u), mismatches=len(differences),
        same_signature=not differences, names=",".join(f"{s}/{k}" for s,k in differences)))
    def rows(group):
        return [{x["step"]:x for x in out[group] if x["run"]==r and x["device"]==device}
                for r in (a,b)]
    left, right = rows("counts")
    x,y = rows("steps")
    for step in STEPS:
        tag = dict(**joint,step=step)
        delta = {k:right[step][k]-left[step][k] for k in (*INVARIANT,*EVENTS,"destroy","enqueue")}
        for k in (*INVARIANT,*EVENTS):
            check(out,tag,k+" delta",delta[k],EVENTS.get(k,0) if treatment else 0)
        check(out,tag,"all extra enqueues counted",
              delta["enqueue"],delta["record_api"]+delta["wait_api"]+delta["destroy"])
        out["count_deltas"].append(dict(**pair,step=step,**delta))
        timing = {"saved_"+name:round(x[step][name]-y[step][name],9)
                  for name in x[step] if name.endswith("_ms")}
        out["deltas"].append(dict(**pair,step=step,**timing))
    row = dict(**pair)
    for key in COLUMNS:
        control, candidate = [mean(r[s][key] for s in STEPS) for r in (x,y)]
        row.update({"control_"+key:control,"candidate_"+key:candidate,
                    "saved_"+key:round(control-candidate,9)})
    row.update(min_lead_ms=min(y[s]["min_lead_ms"] for s in STEPS),
        late_pairs=sum(y[s]["late"] for s in STEPS),
        scatter_retained_pct=100*row["candidate_scatter_cover_ms"]/row["control_scatter_cover_ms"],
        union_saved_gt_7_6_ms=row["saved_union_ms"]>7.6,
        main0_22_shorter=row["saved_main0_22_ms"]>0)
    out["pairs"].append(row)


def negative_tests(out):
    sample = signatures(out,HISTORICAL[0],6)
    for key in ("non_event_queue", "normalized_queue", "normalized_api", "collective",
                "kernels", "work_s47", "normalized_physical_s47"):
        broken = dict(sample)
        broken.pop((4,key))
        require(mismatches(sample,broken)==[(4,key)],"missed removed signature",key)


def analyze(args):
    out = defaultdict(list)
    a,b,c,d = args.runs
    seen = set()
    for run,device,files,_ in sources(args,out,args.runs):
        if args.self_test and run in (b,c):
            del files
            continue
        n0 = len(out["issues"])
        process(run,device,files,run in (b,c),out)
        del files
        print(run,device,"checked","new issues",len(out["issues"])-n0,flush=True)
        seen.add((run,device))
    legs = (a,d) if args.self_test else args.runs
    require(seen=={(r,k) for r in legs for k in DEVICES}, "rank coverage")
    count = 2*len(legs)*len(STEPS)
    for key, n in (("steps",count),("counts",count),("frames",28*count),("transitions",27*count)):
        require(len(out[key])==n,"coverage",key,len(out[key]),n)
    for r in legs:
        for device in DEVICES:
            src = [x for x in out["steps"] if x["run"]==r and x["device"]==device]
            totals = {key:mean(x[key] for x in src) for key in src[0] if key.endswith("_ms")}
            out["means"].append(dict(run=r,device=device,steps=len(src),
                transitions=sum(x["transitions"] for x in src),
                late_pairs=sum(x["late"] for x in src),
                minimum_lead_ms=min(x["min_lead_ms"] for x in src),**totals))
    comparisons = [(a,d,"BB",False)]
    if not args.self_test:
        comparisons = [(a,b,"BN",True), (d,c,"NB",True)] + comparisons + [(b,c,"NN",False)]
    for left,right,order,treatment in comparisons:
        for device in DEVICES:
            compare(out,left,right,device,order,treatment)
    if args.self_test:
        negative_tests(out)
    direct = [r for r in out["pairs"] if r["order"] in ("BN","NB")]
    result = dict(runs=list(legs),historical_B_only=args.self_test,steps=len(out["steps"]),
        frames=len(out["frames"]),transitions=len(out["transitions"]),
        structural_pass=not out["issues"],issue_count=len(out["issues"]),
        first_issue=next(iter(out["issues"]),None),
        scripts={p:sha((HERE/p).read_bytes()) for p in ("analyze.py","ingest.py","timeline.py")})
    if not args.self_test:
        require(len(direct)==4,"direct comparisons")
        result.update(all_union_saved_gt_7_6_ms=all(r["union_saved_gt_7_6_ms"] for r in direct),
            all_main0_22_shorter=all(r["main0_22_shorter"] for r in direct),
            min_scatter_retained_pct=min(r["scatter_retained_pct"] for r in direct),
            min_replay_lead_ms=min(r["min_lead_ms"] for r in direct),
            no_late_pair=not any(r["late_pairs"] for r in direct))
    return out,result


def report(args, out, result):
    files = {}
    for key,rows in sorted(out.items()):
        if not rows:
            continue
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        files[key+".csv"] = buf.getvalue().encode()
    files["summary.json"] = (json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    files["results.sha256"] = "".join(f"{sha(v)}  {k}\n" for k,v in sorted(files.items())).encode()
    print(files["summary.json"].decode(),flush=True)
    if args.check:
        require({x.name for x in args.out.iterdir()}==set(files),"output file list changed")
        for name, data in files.items():
            require((args.out/name).read_bytes()==data,"changed output",name)
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        for name, data in files.items():
            (args.out/name).write_bytes(data)
    if out["issues"]:
        raise SystemExit(2)
    print("HISTORICAL_B_CHECK_OK" if args.self_test else "STRUCTURE_OK",
          "verified" if args.check else "created",args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ROOT/"preview.tgz")
    p.add_argument("--manifest",type=Path,default=ROOT/"refs/traces.sha256")
    p.add_argument("--archive-sha256")
    p.add_argument("--manifest-sha256")
    p.add_argument("--runs",nargs=4,metavar=("B1","N1","N2","B2"),default=DEFAULT)
    p.add_argument("--out", type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--history",type=Path,default=ROOT.parent/"Qwen3-MoE-Infra67-epoch/bs_l2")
    args = p.parse_args()
    if args.self_test:
        args.runs=HISTORICAL
        args.archive=args.history/"preview.tgz"
        args.manifest=args.history/"inputs.sha256"
        args.archive_sha256="4fdc96f3529b086c8603325f990f70a6dc0f03cff0bd278be009cd240fb332d1"
        args.manifest_sha256="94ece89c60c9d22388e5c27ba61426d1097cd47f8f8038e992a91143bdcc8d96"
    if not args.archive_sha256 or not args.manifest_sha256 or len(set(args.runs))!=4:
        p.error("supply both SHA-256 digests and four distinct run names in B1 N1 N2 B2 order")
    args.out=(args.out or HERE/("history" if args.self_test else "replay")).resolve()
    if HERE not in args.out.parents:
        p.error("--out must be below firstnode/l2")
    if args.out.exists() and not args.check:
        p.error("output already exists, use --check or a new --out")
    report(args,*analyze(args))


if __name__ == "__main__":
    main()
