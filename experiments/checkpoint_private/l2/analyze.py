"""Independent B/P Level2 replay. Never overwrite a prior result, even on failure."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import sys
import traceback

sys.dont_write_bytecode = True
from ingest import DEVICES, FIXTURE, RUNS, STEPS, digest, one, packed, require, sha, sources
from review import process
from windows import mark
from costs import account

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SAME = ("queue","service","acl","extended_acl","comm","comm_tasks","noncompute","logical","replay")
REPEAT = ("stream","physical","event_slots","stream_work","stream_all","aten_outer")
METRICS = ("union_ms","trace_union_ms","main_ms","replay_ms","auxiliary_ms","host_forward_ms",
           "stage_ms","free_ms","computing_ms","nonoverlap_comm_ms","input_free_ms",
           "noninput_free_ms","cast_to_zero_ms","sort_to_memset_ms","sort_to_cumsum_end_ms",
           "fill_to_memset_ms","linear_to_cumsum_end_ms","sort_to_gmm1_ms","gmm1_to_gmm2_end_ms",
           "second_tail_ms","sort_to_gather2_ms","sort_to_gather2_end_ms","forward_span_ms",
           "first_free_ms","second_free_ms","div_ms","gather1_ms","linear_ms","primary_ms",
           "range_ms","inverse_ms","first_wait_ms","first_wait_on_primary_ms","first_ready_gap_ms",
           "second_wait_ms","second_ready_gap_ms","host_sort_to_cumsum_ms","host_sort_to_gather2_ms")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ROOT/"preview.tgz")
    p.add_argument("--archive-sha256",help="add an external digest of the complete .tgz")
    p.add_argument("--manifest",type=Path,default=ROOT/"refs/traces.sha256")
    p.add_argument("--manifest-sha256",help="required for real measurements, use the capture log")
    p.add_argument("--out",type=Path,help="new output directory, or existing result with --check")
    p.add_argument("--check",action="store_true",help="byte-compare without writing any files")
    p.add_argument("--self-test",action="store_true",help="replay scratch db and d2b as historical B controls")
    p.add_argument("--history",type=Path,default=ROOT.parent/"Qwen3-MoE-Infra67-scratch")
    args = p.parse_args()
    if not args.self_test and not (args.manifest_sha256 and args.archive_sha256):
        p.error("use --manifest-sha256 and --archive-sha256 from the original capture log")
    args.out = args.out or HERE/("history" if args.self_test else "replay")
    return args


def exception(out, name, device, exc):
    e = traceback.extract_tb(exc.__traceback__)[-1]
    out["issues"].append(dict(run=name, device=device, step="",frame="",
        test=f"{Path(e.filename).name} {e.name}:{e.lineno}", actual=f"{type(exc).__name__} {str(exc)[:1200]}",
        expected="complete export and valid connections"))


def select(rows, run, device):
    return [x for x in rows if x["run"]==run and x["device"]==device]


def aggregate(run,d,out):
    tag = dict(run=run,device=d)
    merged = {}
    for name in ("steps","intervals","counts"):
        rows = select(out[name],run,d)
        if not mark(out,tag,name+" steps",[x["step"] for x in rows],list(STEPS)):
            return None
        for row in rows:
            merged.setdefault(row["step"],{}).update(row)
    stats = dict(**tag)
    for k,value in merged[4].items():
        if isinstance(value,(float,int)) and k not in ("step","device","replay_stream","auxiliary_stream"):
            stats[k] = mean(row[k] for row in merged.values())
    stats["free_pct"] = 100*sum(x["free_ms"] for x in merged.values())/sum(x["stage_ms"] for x in merged.values())
    for label,source in (("gather1_on_primary","gather1"),("inverse_on_main","inverse"),
                         ("div_on_primary","div"),("first_wait_on_primary","first_wait")):
        numerator = stats[label+"_ms"]
        denominator = stats[source+"_ms"]
        stats[label+"_of_"+source+"_pct"] = 100*numerator/denominator if denominator else ""
    out["means"].append(stats)
    return merged


def compare(left,right,order,d,seq,merged,out,repeat):
    pair = dict(order=order,control=left,candidate=right,device=d)
    keys = [(r,d) for r in (left,right)]
    if not all(k in seq for k in keys):
        return
    tag = dict(run=left+"/"+right,device=d)
    a,b = [seq[k] for k in keys]
    row = dict(**pair)
    passed = True
    for key,x in a.items():
        y = b[key]
        same = x==y
        row["same_"+key] = same
        required = key in SAME or (repeat and key in REPEAT)
        if not same:
            i = next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
            out["differences"].append(dict(**pair,category=key,required=required,
                first_index=i,control_n=len(x),candidate_n=len(y),
                control_around=packed(x[max(0,i-2):i+3]),candidate_around=packed(y[max(0,i-2):i+3])))
            if required:
                passed = False
                mark(out,tag,"mismatch "+key+" at "+str(i),y[i:i+1],x[i:i+1])
    for key in ("aten","raw_queue"):
        aa,bb = Counter(a[key]),Counter(b[key])
        for n in sorted(aa.keys()|bb.keys()):
            if aa[n]!=bb[n]:
                out["count_changes"].append(dict(**pair,category=key,name=n,control_n=aa[n],
                    candidate_n=bb[n],delta=bb[n]-aa[n]))
    records = [one(select(out["submitted"],run,d),run,d) for run in (left,right)]
    for name in ("enqueue","non_event","kernels","hostargs","handle","copies","comm","destroy",
                 "wait_api","record_api","event_wait","event_record","physical"):
        row[name+"_delta"] = records[1][name]-records[0][name]
    wait_delta = 0 if repeat else 56
    def counters(r):
        return {x["step"]:x for x in select(out["counts"],r,d)}
    u,v = counters(left),counters(right)
    for step in STEPS:
        part = dict(**tag,step=step)
        a0,b0 = u[step],v[step]
        change = {k:b0[k]-a0[k] for k in a0 if k not in ("run","device","step","stream_events")}
        for key in ("non_event","hostargs","handle","copies","nodes","physical_without_events_or_profile",
                    "waits_without_visible_task"):
            passed &= mark(out,part,key+" count change",change[key],0)
        for key in ("event_wait","wait_api"):
            passed &= mark(out,part,key+" count change",change[key],wait_delta)
        passed &= mark(out,part,"physical delta from events",change["physical_without_profile"],
                       change["event_record"]+change["event_wait"])
        passed &= mark(out,part,"enqueue delta from events",change["enqueue"],
                       change["destroy"]+change["record_api"]+change["wait_api"])
        passed &= mark(out,part,"record count",change["event_record"]==0 if repeat else
                       change["event_record"]>=28*4,True)
        out["event_changes"].append(dict(**pair,step=step,
            other_record_delta=change["event_record"]-(0 if repeat else 28*4),
            **{k+"_delta":v for k,v in change.items()}))
    for name in ("non_event","kernels","hostargs","handle","copies","comm"):
        passed &= mark(out,tag,"unchanged "+name,row[name+"_delta"],0)
    passed &= mark(out,tag,"physical delta limited to events",row["physical_delta"],
                  row["event_wait_delta"]+row["event_record_delta"])
    row["sequence_checks_pass"] = passed
    out["checks"].append(row)
    if repeat or any(merged.get(k) is None for k in keys):
        return
    a,b = [merged[k] for k in keys]
    for step in STEPS:
        delta = dict(**pair,step=step)
        for name in METRICS:
            delta["saved_"+name] = round(a[step][name]-b[step][name],9)
        out["deltas"].append(delta)
    result = dict(**pair)
    for name in METRICS:
        base = mean(x[name] for x in a.values())
        test = mean(x[name] for x in b.values())
        result["control_"+name] = base
        result["candidate_"+name] = test
        result["saved_"+name] = round(base-test,9)
    result.update(primary_gather_frames=sum(x["primary_gather_overlaps"] for x in b.values()),
        inverse_before_gmm2_frames=sum(x["inverse_ready_before_gmm2"] for x in b.values()),
        candidate_overlap_ms=mean(x["first_overlap_ms"] for x in b.values()),
        candidate_gather_on_primary_ms=mean(x["gather1_on_primary_ms"] for x in b.values()),
        candidate_inverse_on_main_ms=mean(x["inverse_on_main_ms"] for x in b.values()))
    out["pairs"].append(result)


def timing(out):
    delays = defaultdict(list)
    for name in ("links","events"):
        for row in out[name]:
            if row["role"]=="other":
                continue
            for field in ("outer_prepare_us","inner_prepare_us","enqueue_us","signed_wait_us",
                          "service_us","consumer_to_api_us","api_us","dequeue_lead_us","hardware_us"):
                if row[field]=="":
                    continue
                key = (row["run"],row["device"],row["role"],field)
                delays[key].append(row[field])
    for (r,d,role,name),values in sorted(delays.items()):
        vals = sorted(values)
        n = len(vals)
        out["latency"].append(dict(run=r,device=d,role=role,metric=name,n=n,mean=mean(vals),
            minimum=vals[0],p50=median(vals),p95=vals[ceil(.95*n)-1],
            p99=vals[ceil(.99*n)-1],maximum=vals[-1]))


def analyze(args):
    out,seq,merged = defaultdict(list),{},{}
    runs = FIXTURE if args.self_test else RUNS
    planned = {(r,d) for r in runs for d in DEVICES}
    try:
        for r,d,files,refs in sources(args,out):
            before = len(out["issues"])
            try:
                seq[r,d] = process(r,d,files,refs,out)
                merged[r,d] = aggregate(r,d,out)
                print(r,d,"new differences",len(out["issues"])-before,flush=True)
            except Exception as e:
                exception(out,r,d,e)
                print(r,d,"incomplete",str(e)[:320],flush=True)
            del files
    except Exception as e:
        exception(out,"sources","",e)
    mark(out,{},"completed rank exports",sorted(seq),sorted(planned))
    expected = [("db","d2b","BB")] if args.self_test else [("db","dp","BP"),("d2b","d2p","PB"),
                                                           ("db","d2b","BB"),("dp","d2p","PP")]
    for left,right,order in expected:
        for d in DEVICES:
            try:
                compare(left,right,order,d,seq,merged,out,order in ("BB","PP"))
            except Exception as e:
                exception(out,left+"/"+right,d,e)
    timing(out)
    mark(out,{},"verified file count",len(out["inputs"]),3*len(planned))
    mark(out,{},"frame coverage",len(out["frames"]),84*len(planned))
    mark(out,{},"pair count",len(out["pairs"]),0 if args.self_test else len(planned)//2)
    mark(out,{},"coverage",len(out["coverage"]),0 if args.self_test else 336)
    mark(out,{},"sequence checks",len(out["checks"]),len(expected)*2)
    if len(out["frames"])==84*len(planned):
        try:
            account(out,args.self_test)
        except Exception as e:
            exception(out,"accounting","",e)
    clean = not out["issues"]
    heads = ("order","device","saved_union_ms","saved_sort_to_cumsum_end_ms","saved_fill_to_memset_ms",
             "saved_second_tail_ms","saved_sort_to_gather2_ms","primary_gather_frames",
             "candidate_gather_on_primary_ms","candidate_inverse_on_main_ms","inverse_before_gmm2_frames")
    results = [{k:row[k] for k in heads} for row in out["pairs"]]
    valid = clean and not args.self_test
    summary = dict(self_test=args.self_test,runs=runs,inputs=len(out["inputs"]),frames=len(out["frames"]),
        sources=out["sources"],structural_pass=clean,issue_count=len(out["issues"]),
        first_issue=out["issues"][0] if out["issues"] else None,pairs=results,
        bp_pb_kernel_union_shorter=valid and all(r["saved_union_ms"]>0 for r in results),
        bp_pb_union_saved_gt_7_6ms=valid and all(r["saved_union_ms"]>7.6 for r in results),
        inverse_complete_before_gmm2=valid and all(r["inverse_before_gmm2_frames"]==84 for r in results),
        bp_pb_second_window_shorter=valid and all(r["saved_second_tail_ms"]>0 for r in results),
        assessed_training_or_level0=False)
    return out,summary


def report(args,out,summary):
    payload = {}
    for name, rows in out.items():
        if not rows:
            continue
        buf = io.StringIO()
        wr = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
        payload[name+".csv"] = buf.getvalue().encode("utf8")
    payload["summary.json"] = (json.dumps(summary,indent=2,allow_nan=False)+"\n").encode("utf8")
    payload["results.sha256"] = "".join(f"{sha(data)}  {name}\n" for name,data in sorted(payload.items())).encode()
    for name,data in payload.items():
        target = args.out/name
        if args.check:
            require(target.read_bytes()==data,"result differs",name)
        else:
            with target.open("xb") as fp:
                fp.write(data)


def main():
    args = cli()
    if not args.self_test and not args.check:
        if args.out.exists():
            raise SystemExit(f"Refusing to replace {args.out}. Use --check or a new --out directory.")
        args.out.mkdir(parents=True,exist_ok=False)
    out,summary = analyze(args)
    if not args.self_test:
        report(args,out,summary)
    print(json.dumps(summary,indent=2,allow_nan=False))
    if not summary["structural_pass"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
