"""Offline, diagnostic-only crossover analysis. Standard library, Python 3.10+.

    python -I -B -X utf8 crosscheck.py --root . --out analysis
    python -I -B -X utf8 crosscheck.py --root . --out analysis --check

Read only phases.json, cross.json and (if available) labels.json. No imports
from the measurement directory. See summary.json for the contrast definitions.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import tempfile

RUNS = ("p1b","p2b","p1s","p2s","c1x","c2x","c3x","c4x")
PAIRS = {"fixed_B": RUNS[:2], "fixed_S": RUNS[2:4], "cross_12": RUNS[4:6], "cross_34": RUNS[6:]}
COLS = "wall mono cpu core voluntary involuntary size enabled running cycles inst front back l1i l1d end".split()
PHASES = "batch shape h2d zero lookup forward backward dense_step table_step".split()
MARKS = ("before","after","forward","backward","done")
SPANS = {"batch":("before","after"), "forward":("forward","backward"),
         "backward":("backward","done"), "fb":("forward","done")}
RAW = ("cycles","inst","front","back","l1i","l1d","voluntary","involuntary")
MEASURE = range(10,60)
MIN_RUNNING = .995


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def integer(n):
    return type(n) is int and n>=0


def bit(b):
    return integer(b) and b<=1


def json_file(path, base, inventory):
    raw = path.read_bytes()
    inventory[path.relative_to(base).as_posix()] = sha256(raw).hexdigest()
    def strict(items):
        obj = dict(items)
        require(len(obj)==len(items),f"Duplicate key in {path}")
        return obj
    return json.loads(raw,object_pairs_hook=strict)


def mean(values):
    return fmean(values) if values else None


def contrast(a,b):
    return fmean(a)-fmean(b) if a and b else None


def sample_delta(a,b,where):
    d = {key:b[key]-a[key] for key in COLS}
    require(d["enabled"]>0 and 0<d["running"]<=d["enabled"] and d["inst"]>0 and d["cycles"]>0,
            ("invalid PMU interval",where))
    return dict(elapsed_ms=d["mono"]/1e6,cpu_ms=d["cpu"]/1e6,
                **{key:d[key] for key in RAW},
                ipc=d["inst"]/d["cycles"],front_per_cycle=d["front"]/d["cycles"],
                back_per_cycle=d["back"]/d["cycles"],l1i_mpki=1000*d["l1i"]/d["inst"],
                l1d_mpki=1000*d["l1d"]/d["inst"],core_changed=int(a["core"]!=b["core"]),
                running_fraction=d["running"]/d["enabled"])


def read_run(root,run,rank,tables,inputs):
    path = root/run/f"rank00{rank}"
    phases = json_file(path/"phases.json",root,inputs)
    cross = json_file(path/"cross.json",root,inputs)
    require(phases["rank"]==cross["rank"]==rank and phases["steps"]==len(phases["records"])==60
            and len(cross["steps"])==60 and phases["warmup"]==cross["warm"]==10
            and phases["mode"]=="phase" and phases["skipped"]==0 and integer(cross["tid"])
            and cross["tid"]>0 and cross.get("run",run)==run and cross["columns"]==COLS,("window or rank",path))
    data = []
    last = None
    end = 0
    for i,(stage,row) in enumerate(zip(phases["records"],cross["steps"])):
        key = (run,rank,i)
        label,active,previous = (row[k] for k in ("label","active","previous"))
        require(integer(row["step"]) and row["step"]==i and all(bit(k) for k in (label,active,previous))
                and active==(label if run.endswith("x") else int(run.endswith("s")))
                and (not i or previous==cross["steps"][i-1]["active"]),("switch history",key))
        if i==0 and "run" in cross:
            require(previous==int(run.endswith("s")),("initial policy",key))
        require(integer(row["writes"]) and integer(row["visits"]) and
                (row["writes"],row["visits"])==(28*active,868*active),("activation",key))
        extra = {"joins","unexpected","fallback"}
        if extra.intersection(row):
            require(extra<=row.keys() and all(integer(row[k]) for k in extra)
                    and (row["joins"],row["unexpected"],row["fallback"])==(56*active,0,0),
                    ("join or fallback",key))
        require(integer(stage["begin_ns"]) and integer(stage["end_ns"]) and
                end<=stage["begin_ns"]<stage["end_ns"],("phase clock",key))
        end = stage["end_ns"]
        host = {k+"_ms":stage[k] for k in PHASES}
        require(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in host.values()) and
                abs(math.fsum(host.values())-(end-stage["begin_ns"])/1e6)<=1e-6,("phase sum",key))
        host["fb_ms"] = stage["forward"]+stage["backward"]
        host["optimizers_ms"] = stage["dense_step"]+stage["table_step"]
        meta = dict(run=run,rank=rank,device=6+rank,tid=cross["tid"],step=i,measured=int(i>=10),
                    label=label,previous_label=cross["steps"][i-1]["label"] if i else None,
                    active=active,previous=previous,visits=row["visits"],writes=row["writes"],
                    joins=row.get("joins"),unexpected=row.get("unexpected"),fallback=row.get("fallback"))
        tables["steps"].append(dict(**meta,begin_ns=stage["begin_ns"],end_ns=end,**host))
        counters = {}
        for mark in MARKS:
            values = row[mark]
            require(len(values)==len(COLS) and all(integer(x) for x in values),("PMU schema",key,mark))
            s = counters[mark] = dict(zip(COLS,values))
            require(s["size"]==6 and s["running"]<=s["enabled"] and s["core"]<2**31,("PMU group",key,mark))
            if last is not None:
                require(s["mono"]>last["mono"] and all(s[k]>=last[k] for k in ("cpu","enabled","running",*RAW)),
                        ("nonmonotone per-thread counters",key,mark))
            last = s
        # The phase and PMU callbacks for a shared line can run in either order.
        # Require an overlapping step and report the offsets instead of forcing
        # the 250 and 251 timestamps to coincide.
        require(counters["before"]["mono"]<end and counters["done"]["mono"]>stage["begin_ns"],
                ("disjoint PMU and phase clocks",key))
        metrics = dict(host)
        for span,(start,stop) in SPANS.items():
            a,b = counters[start],counters[stop]
            values = sample_delta(a,b,(key,span))
            if span=="batch":
                require(abs(values["elapsed_ms"]-stage["batch"])<3,("batch boundaries",key))
            tables["pmu"].append(dict(**meta,span=span,start_core=a["core"],end_core=b["core"],
                start_us=(a["mono"]-stage["begin_ns"])/1000,end_us=(b["mono"]-stage["begin_ns"])/1000,
                enabled_ns=b["enabled"]-a["enabled"],running_ns=b["running"]-a["running"],
                adequate=int(values["running_fraction"]>=MIN_RUNNING),**values))
            metrics.update({f"{span}_pmu_{k}":v for k,v in values.items()})
        data.append((meta,metrics))
    labels = [x["label"] for x,_ in data]
    require(sum(labels[:10])==5 and sum(labels[10:])==25,("unbalanced label windows",path))
    counts = Counter(zip(labels[9:-1],labels[10:]))
    require(len(counts)==4 and all(12<=v<=13 for v in counts.values()),("unbalanced lag assignment",path))
    return data


def counts(rows,prior,now):
    cell = Counter((x[prior],x[now]) for x,_ in rows)
    a,b,c,d = (cell[i,j] for i,j in ((0,0),(0,1),(1,0),(1,1)))
    denominator = math.sqrt((a+b)*(c+d)*(a+c)*(b+d))
    return dict(n00=a,n01=b,n10=c,n11=d,full_support=int(min(a,b,c,d)>0),
                phi=(a*d-b*c)/denominator if denominator else None,
                previous_1_if_current_0=c/(a+c) if a+c else None,
                previous_1_if_current_1=d/(b+d) if b+d else None)


def four_cells(means):
    """State sequence is previous,current. Give each of the four cells equal weight."""
    have = all(v is not None for v in means)
    a,b,c,d = means
    return dict(mean00=a,mean01=b,mean10=c,mean11=d,
                current_given_prev0=a-b if have else None,current_given_prev1=c-d if have else None,
                previous_given_now0=a-c if have else None,previous_given_now1=b-d if have else None,
                current_balanced=(a-b+c-d)/2 if have else None,
                previous_balanced=(a-c+b-d)/2 if have else None,
                interaction=(a-b)-(c-d) if have else None)


def run_summary(tables,run,rank,rows,metrics):
    meta = dict(run=run,device=rank+6)
    for prior,now in (("previous_label","label"),("previous","active")):
        cells = counts(rows,prior,now)
        tables["transitions"].append(dict(**meta,history=prior,current=now,**cells))
    # Actual state is constant for the fixed-arm controls. All their contrasts
    # use the assigned pseudo-label, including its previous-step value.
    for metric in metrics:
        by = [[],[]]
        prev = [[],[]]
        cells = [[],[],[],[]]
        values = []
        for info,z in rows:
            i,j = info["previous_label"],info["label"]
            v = z[metric]
            values.append(v)
            prev[i].append(v)
            by[j].append(v)
            cells[2*i+j].append(v)
        tables["runs"].append(dict(**meta,metric=metric,pseudo=int(run.startswith("p")),n=len(rows),
            mean=fmean(values),sd=stdev(values),label0=fmean(by[0]),label1=fmean(by[1]),
            label_delta=contrast(*by),previous_label_delta=contrast(*prev),
            **four_cells([mean(x) for x in cells])))


def pmu_summary(tables):
    groups = defaultdict(list)
    for row in tables["pmu"]:
        if row["measured"]:
            groups[row["run"],row["device"],row["span"]].append(row)
    for (run,dev,span),all_rows in groups.items():
        for label in ("all",0,1):
            rows = [r for r in all_rows if label=="all" or r["label"]==label]
            def total(field):
                return sum(r[field] for r in rows)
            def histogram(field):
                return json.dumps(Counter(r[field] for r in rows),sort_keys=True,separators=(",",":"))
            tables["pmu_runs"].append(dict(run=run,device=dev,span=span,label=label,n=len(rows),
                start_cores=histogram("start_core"),end_cores=histogram("end_core"),
                endpoint_changes=total("core_changed"),voluntary=total("voluntary"),
                involuntary=total("involuntary"),low_coverage=sum(not r["adequate"] for r in rows),
                min_running=min(r["running_fraction"] for r in rows),
                running_ratio=total("running_ns")/total("enabled_ns"),
                ipc=total("inst")/total("cycles"),l1i_mpki=1000*total("l1i")/total("inst"),
                l1d_mpki=1000*total("l1d")/total("inst"),cycles=total("cycles"),inst=total("inst"),
                front=total("front"),back=total("back"),l1i=total("l1i"),l1d=total("l1d")))


def pair_summary(tables,pair,names,rank,data,metrics):
    """Within each step, always subtract label 1 from label 0."""
    a,b = names
    rows = []
    for i in MEASURE:
        left,right = data[a,rank][i],data[b,rank][i]
        forward = left[0]["label"]==0
        zero,one = (left,right) if forward else (right,left)
        require(zero[0]["previous_label"]+one[0]["previous_label"]==1,(pair,i,"lag complement"))
        stay = zero[0]["previous_label"]==0
        delta = {k:zero[1][k]-one[1][k] for k in metrics}
        tables["pair_steps"].append(dict(pair=pair,device=rank+6,step=i,direction="01" if forward else "10",
            run0=zero[0]["run"],run1=one[0]["run"],label_stayed=int(stay),
            previous0=zero[0]["previous"],previous1=one[0]["previous"],**delta))
        rows.append((forward,stay,delta))
    for metric in metrics:
        cells = {(f,s):[z[metric] for forward,stay,z in rows if f==forward and s==stay]
                 for f in (True,False) for s in (True,False)}
        fst,fsw,rst,rsw = (mean(cells[k]) for k in ((True,True),(True,False),(False,True),(False,False)))
        require(None not in (fst,fsw,rst,rsw),("missing direction or lag stratum",pair,rank))
        fwd = cells[True,True]+cells[True,False]
        rev = cells[False,True]+cells[False,False]
        stay_only = cells[True,True]+cells[False,True]
        switch_only = cells[True,False]+cells[False,False]
        delta = fmean(fwd+rev)
        drift = (fmean(fwd)-fmean(rev))/2
        left,right = (fmean(data[n,rank][i][1][metric] for i in MEASURE) for n in names)
        require(math.isclose(drift,left-right,rel_tol=1e-9,abs_tol=1e-5),("drift identity",metric))
        # Equal-weight directions and lag strata. In a stay pair the previous
        # assignment has the same sign. In a switch pair its sign is reversed.
        tables["pairs"].append(dict(pair=pair,device=rank+6,metric=metric,pseudo=int(a.startswith("p")),
            run_first=a,run_second=b,first_mean=left,second_mean=right,run_drift=left-right,
            forward_n=len(fwd),reverse_n=len(rev),forward=fmean(fwd),reverse=fmean(rev),
            label_delta=delta,sd=stdev(fwd+rev),stay_n=len(stay_only),switch_n=len(switch_only),
            stay_delta=fmean(stay_only),switch_delta=fmean(switch_only),
            forward_stay=fst,forward_switch=fsw,reverse_stay=rst,reverse_switch=rsw,
            current_balanced=(fst+fsw+rst+rsw)/4,previous_balanced=(fst-fsw+rst-rsw)/4))


def factorial(tables,rank,data,metrics):
    """Compare all four states at exactly the same step where both masks allow it."""
    by_metric = defaultdict(list)
    for step in MEASURE:
        cells = [[],[],[],[]]
        for name in RUNS[4:]:
            meta,x = data[name,rank][step]
            cells[2*meta["previous"]+meta["active"]].append(x)
        full = all(cells)
        for metric in metrics:
            stats = four_cells([mean([row[metric] for row in c]) for c in cells])
            if full:
                by_metric[metric].append(stats)
            tables["factorial_steps"].append(dict(device=6+rank,step=step,metric=metric,
                full_support=int(full),n00=len(cells[0]),n01=len(cells[1]),n10=len(cells[2]),n11=len(cells[3]),
                **stats))
    for metric in metrics:
        supported = by_metric[metric]
        stats = {k:mean([row[k] for row in supported]) for k in four_cells([None]*4)}
        tables["factorial"].append(dict(device=6+rank,metric=metric,matched_steps=len(supported),
                                        total_steps=len(MEASURE),**stats))


def sensitivity(tables):
    runs = {(r["device"],r["metric"],r["run"]):r for r in tables["runs"]}
    pairs = {(r["device"],r["metric"],r["pair"]):r for r in tables["pairs"]}
    for stat in tables["factorial"]:
        key = stat["device"],stat["metric"]
        pb,ps,x,y = (pairs[(*key,p)] for p in PAIRS)
        first,second = (runs[(*key,b)]["mean"]-runs[(*key,s)]["mean"]
                        for b,s in (("p1b","p1s"),("p2b","p2s")))
        controls = [runs[(*key,n)] for n in RUNS[:4]]
        placebo = max(abs(c["label_delta"]) for c in controls)
        paired_placebo = max(abs(c["label_delta"]) for c in (pb,ps))
        previous_placebo = max(abs(c["previous_balanced"]) for c in (pb,ps))
        cross = fmean([x["label_delta"],y["label_delta"]])
        balanced = fmean([x["current_balanced"],y["current_balanced"]])
        previous = fmean([x["previous_balanced"],y["previous_balanced"]])
        tables["sensitivity"].append(dict(device=key[0],metric=key[1],
            B_run1_minus_run2=pb["run_drift"],S_run1_minus_run2=ps["run_drift"],
            fixed_B_minus_S_1=first,fixed_B_minus_S_2=second,fixed_B_minus_S_mean=(first+second)/2,
            fixed_B_pseudo=pb["label_delta"],fixed_S_pseudo=ps["label_delta"],
            max_abs_single_pseudo=placebo,max_abs_paired_pseudo=paired_placebo,
            max_abs_previous_pseudo=previous_placebo,
            cross12=x["label_delta"],cross34=y["label_delta"],cross_mean=cross,
            cross_min=min(x["label_delta"],y["label_delta"]),cross_max=max(x["label_delta"],y["label_delta"]),
            cross_pair_same_sign=int(x["label_delta"]*y["label_delta"]>0),
            abs_cross_above_paired_pseudo=int(abs(cross)>paired_placebo),
            abs_cross_above_single_pseudo=int(abs(cross)>placebo),
            current_balanced=balanced,previous_balanced=previous,
            previous12=x["previous_balanced"],previous34=y["previous_balanced"],
            previous_pair_same_sign=int(x["previous_balanced"]*y["previous_balanced"]>0),
            abs_previous_above_pseudo=int(abs(previous)>previous_placebo),
            matched_steps=stat["matched_steps"],matched_current=stat["current_balanced"],
            matched_previous=stat["previous_balanced"]))


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf8")


def analyze(root):
    """Return deterministic report bytes. No executable measurement code is loaded."""
    root = Path(root)
    tables,inputs = defaultdict(list),{}
    data = {(run,i):read_run(root,run,i,tables,inputs) for run in RUNS for i in (0,1)}
    labels = {n:[x["label"] for x,_ in data[n,0]] for n in RUNS}
    for run in RUNS:
        require(labels[run]==[x["label"] for x,_ in data[run,1]],("rank label mismatch",run))
        require([x["previous"] for x,_ in data[run,0]]==[x["previous"] for x,_ in data[run,1]],
                ("rank policy history mismatch",run))
    for a,b in PAIRS.values():
        require(all(left+right==1 for left,right in zip(labels[a],labels[b])),("noncomplementary",a,b))
    if (root/"labels.json").exists():
        registered = json_file(root/"labels.json",root,inputs)
        require(registered==labels and all(bit(v) for seq in registered.values() for v in seq),
                "Observed assignment differs from labels.json")
    metrics = tuple(data[RUNS[0],0][0][1])
    for rank in (0,1):
        for run in RUNS:
            run_summary(tables,run,rank,data[run,rank][10:],metrics)
        for pair,names in PAIRS.items():
            pair_summary(tables,pair,names,rank,data,metrics)
        factorial(tables,rank,data,metrics)
    pmu_summary(tables)
    sensitivity(tables)
    low = [x for x in tables["pmu"] if x["measured"] and not x["adequate"]]
    summary = dict(
        diagnostic_only=True,measured_steps_per_run=50,measured_zero_based=[10,59],runs=list(RUNS),
        registered_labels_checked="labels.json" in inputs,
        assignments_equal_first_pair=labels["p1b"]==labels["p1s"]==labels["c1x"],
        duplicate_cross_schedule=labels["c1x"] in (labels["c3x"],labels["c4x"]),
        coverage_limit=MIN_RUNNING,low_coverage_measured_spans=len(low),
        pmu_coverage_ok=not low,
        fully_matched_steps_per_device={str(x["device"]):x["matched_steps"] for x in tables["factorial"]
                                        if x["metric"]=="batch_ms"},
        interpretation=[
            "Only host phase and per-thread PMU diagnostics. No throughput inference or removal of input work.",
            "The assignment takes effect at line 250 after batch, H2D and lookup. Current-label differences before it are controls.",
            "For crossed runs, label 0 is B and label 1 is S. Fixed arms use pseudo-labels. Deltas are 0 minus 1.",
            "Phase forward starts at 250. PMU batch 229-231, forward 251-258, backward 258-263, fb 251-263.",
            "steps and pmu include warmup. Other tables use all 50 measured steps except the separate factorial support analysis.",
            "runs contains within-process means and differences. In pairs, run_drift compares whole first and second runs.",
            "pair_steps aligns the same step number. Forward has label 0 in the first process and reverse has label 1 there.",
            "Balanced current and previous estimates give equal weight to all four observed cells. Numeric suffixes are previous then current.",
            "Pair balancing averages both directions within each of stay and switch. Half their sum estimates current and half their difference estimates previous.",
            "transitions reports phi as a descriptive binary correlation. Assignment balance cannot exclude earlier history effects.",
            "factorial uses only steps with all four actual states across the two cross pairs. All support counts are in factorial_steps.",
            "sensitivity compares the observed differences with fixed-arm drift and pseudo-label variation. The indicators are descriptive, not statistical tests.",
            "Ratios in runs and pairs are means of per-step values. pmu_runs uses ratios of sums and cumulative PMU event counts.",
            "core_changed compares endpoints only. PMU running fractions below the limit are flagged, retained and never rescaled.",
            "Readings include monitoring overhead. No device timestamp, optimizer correctness or model identity claims are made here.",
        ],
        rows={name:len(rows) for name,rows in tables.items()},input_sha256=inputs)
    outputs = {name+".csv":csv_bytes(rows) for name,rows in tables.items()}
    outputs["summary.json"] = (json.dumps(summary,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    return outputs


def publish(outputs,out,check=False):
    out = Path(out)
    if check:
        require(out.is_dir() and {p.name for p in out.iterdir()}==set(outputs),"Unexpected output inventory")
        for name,expected in outputs.items():
            require((out/name).read_bytes()==expected, f"Byte mismatch: {name}")
    else:
        require(not out.exists(),f"Choose a new --out directory or pass --check: {out}")
        out.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent,prefix=".cross-") as tmp:
            stage = Path(tmp)/"report"
            stage.mkdir()
            for name,raw in outputs.items():
                with (stage/name).open("xb") as stream:
                    stream.write(raw)
            stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path,help="New directory, default ROOT/analysis")
    parser.add_argument("--check",action="store_true",help="Compare existing analysis byte for byte")
    args = parser.parse_args()
    out = args.out or args.root/"analysis"
    outputs = analyze(args.root)
    publish(outputs,out,args.check)
    report = json.loads(outputs["summary.json"])
    print("CROSSCHECK_OK diagnostic_only", "verified" if args.check else "written",out)
    print("Fully matched step numbers",report["fully_matched_steps_per_device"],
          "low PMU coverage spans",report["low_coverage_measured_spans"])
    for row in csv.DictReader(io.StringIO(outputs["sensitivity.csv"].decode())):
        if row["metric"] in ("batch_ms","h2d_ms","fb_ms","dense_step_ms","table_step_ms"):
            print("device",row["device"],row["metric"],"delta 0-1",row["cross_mean"],
                  "previous balanced",row["previous_balanced"],"placebo max",row["max_abs_paired_pseudo"])


if __name__=="__main__":
    main()
