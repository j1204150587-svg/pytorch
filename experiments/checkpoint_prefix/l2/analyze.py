"""Independent PREFIX Level2 replay. Never overwrite a prior result, even on failure."""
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
from ingest import DEVICES, runs_for, pairs_for, repeat_for, STEPS, digest, one, packed, require, sha, sources
from review import process
from windows import mark, controls, policies, MOVED
from costs import account

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SAME = ("queue","service","acl","extended_acl","comm","comm_tasks","noncompute","logical","replay")
REPEAT = ("stream","physical","event_slots","stream_work","stream_all","aten_outer")
METRICS = ("union_ms","early_ms","early_free_ms","early_to_gather2_ms","early_overlap_ms",
           "prefix_on_sort_ms","prefix_on_collect_ms","primary_on_sort_ms","fill_on_sort_ms",
           "linear_on_sort_ms","fill_on_range_ms","pre_to_zero_ms","pre_to_sort_ms",
           "host_pre_to_cumsum_ms","host_pre_to_gather2_ms","sort_core_ms","sort_ms","zero_ms","fill_ms",
           "first_source_wait_ms","inverse_source_wait_ms","trace_union_ms","main_ms","replay_ms","auxiliary_ms","host_forward_ms",
           "stage_ms","free_ms","computing_ms","nonoverlap_comm_ms","input_free_ms",
           "noninput_free_ms","cast_to_zero_ms","sort_to_memset_ms","sort_to_cumsum_end_ms",
           "fill_to_memset_ms","linear_to_cumsum_end_ms","sort_to_gmm1_ms","gmm1_to_gmm2_end_ms",
           "second_tail_ms","sort_to_gather2_ms","sort_to_gather2_end_ms","forward_span_ms",
           "first_free_ms","second_free_ms","div_ms","gather1_ms","linear_ms","primary_ms",
           "range_ms","inverse_ms","first_wait_ms","first_wait_on_primary_ms","first_ready_gap_ms",
           "second_wait_ms","second_ready_gap_ms","host_sort_to_cumsum_ms","host_sort_to_gather2_ms")


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",choices=("bf","pj","bj"),default="bf")
    p.add_argument("--archive",type=Path,default=ROOT/"preview.tgz")
    p.add_argument("--archive-sha256",help="add an external digest of the complete .tgz")
    p.add_argument("--manifest",type=Path,default=ROOT/"refs/traces.sha256")
    p.add_argument("--manifest-sha256",help="required for real measurements, use the capture log")
    p.add_argument("--out",type=Path,help="new output directory, or existing result with --check")
    p.add_argument("--check",action="store_true",help="byte-compare without writing any files")
    p.add_argument("--self-test",action="store_true",help="replay the archived PRIVATE B/P pair and validate its original tables")
    p.add_argument("--history",type=Path,default=ROOT.parent/"Qwen3-MoE-Infra67-private")
    args = p.parse_args()
    if not args.self_test and not (args.manifest_sha256 and args.archive_sha256):
        p.error("use --manifest-sha256 and --archive-sha256 from the original capture log")
    if args.self_test:
        args.pair = "bp"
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
    left_arm,right_arm = left[-1].upper(),right[-1].upper()
    record_delta,wait_delta = (28*(b-a) for a,b in zip(controls(left_arm),controls(right_arm)))
    kernel_delta = 28*(len(MOVED[right_arm])-len(MOVED[left_arm]))
    row["expected_moved_delta_per_step"] = kernel_delta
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
                       change["event_record"]>=record_delta,True)
        out["event_changes"].append(dict(**pair,step=step,
            functional_record_delta=record_delta,other_record_delta=change["event_record"]-record_delta,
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
        part = dict(**tag,step=step)
        passed &= mark(out,part,"auxiliary kernel delta",b[step]["auxiliary"]-a[step]["auxiliary"],kernel_delta)
        passed &= mark(out,part,"main kernel delta",b[step]["main"]-a[step]["main"],-kernel_delta)
        passed &= mark(out,part,"replay kernel delta",b[step]["replay"]-a[step]["replay"],0)
        delta = dict(**pair,step=step)
        for name in METRICS:
            delta["saved_"+name] = round(a[step][name]-b[step][name],9)
        out["deltas"].append(delta)
    row["sequence_checks_pass"] = passed
    result = dict(**pair)
    for name in METRICS:
        base = mean(x[name] for x in a.values())
        test = mean(x[name] for x in b.values())
        result["control_"+name] = base
        result["candidate_"+name] = test
        result["saved_"+name] = round(base-test,9)
    result.update(prefix_sort_frames=sum(x["prefix_sort_overlaps"] for x in b.values()),
        candidate_prefix_sort_ms=mean(x["prefix_on_sort_ms"] for x in b.values()),
        candidate_prefix_collect_ms=mean(x["prefix_on_collect_ms"] for x in b.values()),
        primary_gather_frames=sum(x["primary_gather_overlaps"] for x in b.values()),
        inverse_before_gmm2_frames=sum(x["inverse_ready_before_gmm2"] for x in b.values()),
        candidate_overlap_ms=mean(x["first_overlap_ms"] for x in b.values()),
        candidate_gather_on_primary_ms=mean(x["gather1_on_primary_ms"] for x in b.values()),
        candidate_inverse_on_main_ms=mean(x["inverse_on_main_ms"] for x in b.values()))
    out["pairs"].append(result)


def timing(out):
    delays = defaultdict(list)
    per_step = defaultdict(list)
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
                per_step[(*key,row["step"])].append(row)
    for (r,d,role,name),values in sorted(delays.items()):
        vals = sorted(values)
        n = len(vals)
        out["latency"].append(dict(run=r,device=d,role=role,metric=name,n=n,mean=mean(vals),
            minimum=vals[0],p50=median(vals),p95=vals[ceil(.95*n)-1],
            p99=vals[ceil(.99*n)-1],maximum=vals[-1]))
    for (r,d,role,name,step),rows in sorted(per_step.items()):
        vals = sorted(x[name] for x in rows)
        slow = max(rows,key=lambda x:x[name])
        n = len(rows)
        out["role_step_latency"].append(dict(run=r,device=d,step=step,role=role,metric=name,n=n,
            minimum=vals[0],p50=median(vals),p95=vals[ceil(.95*n)-1],p99=vals[ceil(.99*n)-1],
            maximum=vals[-1],max_frame=slow["frame"],max_queue_cid=slow["cid"],
            max_connection=slow["connection"],max_device_start_ns=slow["start_ns"]))


def analyze(args):
    out,seq,merged = defaultdict(list),{},{}
    runs = runs_for(args.pair)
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
    pairs = pairs_for(args.pair)
    expected = pairs + repeat_for(args.pair)
    for left,right,order in expected:
        for d in DEVICES:
            try:
                compare(left,right,order,d,seq,merged,out,order[0]==order[1])
            except Exception as e:
                exception(out,left+"/"+right,d,e)
    timing(out)
    mark(out,{},"verified file count",len(out["inputs"]),3*len(planned))
    mark(out,{},"frame coverage",len(out["frames"]),84*len(planned))
    mark(out,{},"pair count",len(out["pairs"]),len(planned)//2)
    active = [policies(c.upper()) for c in args.pair]
    mark(out,{},"coverage",len(out["coverage"]),336*sum(any(m) for m in active))
    mark(out,{},"causal edges",len(out["edges"]),672*sum(sum(m) for m in active))
    mark(out,{},"source registrations",len(out["registrations"]),336*sum(4*f+3*p for f,p in active))
    mark(out,{},"sequence checks",len(out["checks"]),len(expected)*2)
    if len(out["frames"])==84*len(planned):
        try:
            account(out,pairs)
        except Exception as e:
            exception(out,"accounting","",e)
    clean = not out["issues"]
    heads = ("order","device","control_early_ms","candidate_early_ms","saved_early_ms",
             "control_union_ms","candidate_union_ms","saved_union_ms","saved_early_to_gather2_ms",
             "saved_sort_to_cumsum_end_ms","saved_second_tail_ms","prefix_sort_frames",
             "candidate_prefix_sort_ms","candidate_prefix_collect_ms","primary_gather_frames",
             "candidate_gather_on_primary_ms","candidate_inverse_on_main_ms","inverse_before_gmm2_frames")
    results = [{k:row[k] for k in heads} for row in out["pairs"]]
    valid = clean and not args.self_test and len(results)==4
    decision = gate(results,valid)
    summary = dict(self_test=args.self_test,pair=args.pair,runs=runs,inputs=len(out["inputs"]),
        frames=len(out["frames"]),covered_frames=len(out["coverage"]),edges=len(out["edges"]),
        registrations=len(out["registrations"]),sources=out["sources"],
        structural_pass=clean,issue_count=len(out["issues"]),
        first_issue=out["issues"][0] if out["issues"] else None,pairs=results,
        **decision,assessed_training_or_level0=False)
    return out,summary


def gate(results,valid):
    valid = valid and len(results)==4
    early = valid and all(r["saved_early_ms"]>0 for r in results)
    whole = valid and all(r["saved_union_ms"]>7.6 for r in results)
    return dict(both_orders_early_shorter=early,both_orders_union_saved_gt_7_6ms=whole,
        device_gate_pass=early and whole,
        prefix_sort_overlap_both_orders=valid and all(r["prefix_sort_frames"]>0 for r in results))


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
