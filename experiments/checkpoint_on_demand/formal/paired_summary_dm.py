"""Postprocess the on-demand campaign with the original rank checks and step windows."""
import argparse
import csv
from datetime import datetime
import hashlib
import math
from pathlib import Path
import re
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"validation"))
from common import ARMS, CKPT, ELF, FROZEN, LIB, check, code, demand, load, read, reuse, sha

PHASES = ("batch", "shape", "h2d", "zero", "lookup", "forward", "backward", "dense_step", "table_step")
STOCK = "cc3bf1add132ec7a8fdf8a8950ebed29820d29e04abcad2621ee1b6c97f1fe64"
LIMIT = 2.0
DM_SHA256 = "a9ed11ef8b57bf26b4ae8b9a90a9a2222a936eb294dd7b99bb6f777d24db8980"
STAGES = ("aa", "steady", "phase", "profile")
EXPECTED = dict(FROZEN)
EXPECTED.update({
    "affinity.sh": "2f6ab5d28d74dea8cfa74d07bca18944f52e9ab3b2abdc7366d514c440c4218c",
    "batch_addr.sh": "8bfd0e08e5c4d355c73e639dc81d92ea5f89176cb7a148c40cca24d147132b58",
    "compare.py": "c4565c51e308a34f22d7a7d66a9efb9de58750c87ed70c63706e8d06f976d9f3",
    "obs/observe.py": "7787064f26d8e7272ed2136daea7d2d5adfb844c588faa188236bdda04d6c7f8",
    "obs/sitecustomize.py": "566f5394fc327aaefd32e68525cd9bc76d1aea818cfbe20272ccd0851a6c01e5",
    "wait_idle.sh": "18c413b5a41b95d6a2e27edb4d386f70b73e1ae74135a3046e75574792198d33",
    "workload/train.py": "dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc",
    "dm.sha256": DM_SHA256,
})


def manifest_name(group):
    check(re.fullmatch(r"[a-z][a-z0-9_]*", group), group)
    return f"paired_{group}.json"


def controls(arms):
    return "a" if arms=="ae" else "a"+arms[0]


def contrasts(arms):
    return [arms]


def plan(arms):
    check(arms in ("be","ce","ae"), ("invalid direct pair",arms))
    blocks = {f"{mode}_{k+k}": (mode, k+k) for k in controls(arms) for mode in ("steady","phase")}
    for mode, count in (("steady",4),("phase",2),("profile",2)):
        for i in range(1,count+1):
            blocks[mode+str(i)] = (mode, arms if i%2 else arms[::-1])
    return blocks


def leg_names(group,key,trial,order):
    prefix = {"steady_aa":"ns","phase_aa":"nf","steady_bb":"bs","phase_bb":"bf","steady_cc":"cs","phase_cc":"cf"}.get(key)
    if not prefix:
        prefix = {"steady":"s","phase":"f","profile":"p"}[key[:-1]] + key[-1]
    return [f"{prefix}_{group}_{trial}_{j}_{a}" for j,a in enumerate(order,1)]


def validate_audit(root, audit, arms):
    """Require full five-arm audit coverage and direct comparisons."""
    report = load(root/audit)
    runs = report["runs"]
    required = {"va1","va2","vb","vc","ve"}
    check(required <= set(runs), ("missing audits",required-set(runs)))
    links = set()
    for n,t in runs.items():
        k = code(n)
        d,r,i = ARMS[k]
        v = t["runner"]
        check(t["ranks"] == 2 and t["warmup"] == 2 and t["measured"] == 3 and t["skipped"] == [0,0]
              and t["dense_samples_equal"] and v["sampling_complete"] and not v["external_pids_sampled"]
              and v["elf"] == ELF and v["overlay_sha256"] == sha(root/CKPT)
              and v["variant_sha256"] == sha(root/f"variant-dm{k}.sh"), ("audit",n))
        rows = [x for x in report["hits"] if x["run"] == n]
        check(sorted(x["device"] for x in rows)==[6,7],("audit ranks",n))
        for x in rows:
            hits = dict(stage_hits=5*r*(x["device"]-6), ready=140*d, replay=140*d, joined=140*d,
                        bound_mark=140*d, integer_calls=560*i, integer_input=280*i,
                        integer_join=280*i, integer_wait=280*i-140*reuse(k), integer_reuse=140*reuse(k),
                        integer_fallback=0,integer_rebind_fallback=0,integer_unexpected=0)
            hits.update(integer_demand_activated=140*demand(k),integer_demand_inactive=0,
                        integer_demand_fallback=0)
            check(all(x[f]==h for f,h in hits.items()), ("audit hits",n,x))
    visits = {(x["run"],x["device"]):x["integer_visits"] for x in report["hits"]}
    for dev in (6,7):
        check(0 < visits["ve",dev] < visits["vc",dev], ("no reduction in observed dispatches",dev))
    for key, pair in report["checks"].items():
        before,after = key.split("-")
        check(before in runs and after in runs and set(pair)=={"rank000","rank001"},key)
        for item in pair.values():
            check(item["reference"] == before and 0<=item["loss_max_abs"]<=.001,key)
            for metric in ("logits","grad","updated","dense","lookup"):
                check(0<=item["maxima"][metric]<=(.01 if metric=="logits" else .03), (key,metric))
        links.add(key)
    required_pairs = {"va1-va2","va1-vb","va1-vc","va1-ve","vb-ve","vc-ve"}
    check(required_pairs <= links, ("missing direct comparison",required_pairs-links))


def pin_files(root,arms,audit):
    check(not Path(audit).is_absolute() and ".." not in Path(audit).parts, audit)
    check(re.fullmatch("[0-9a-f]{64}", DM_SHA256), "set DM_SHA256 before the first run")
    check(sha(root/"dm.sha256")==DM_SHA256, "unexpected demand build")
    expected = dict(EXPECTED)
    for line in read(root/"dm.sha256").splitlines():
        h,p = line.split("  ",1)
        if p == LIB:
            check(h==ELF, p)
        elif p.startswith("variant-dm") or p in (CKPT,"run.sh","launch.sh","overlay/sitecustomize.py"):
            expected[p] = h
    check({CKPT,*(f"variant-dm{k}.sh" for k in "abce")} <= expected.keys(),
          "dm.sha256 must include the tested checkpoint and all four variants")
    for line in read(root/"frozen.sha256").splitlines():
        h,p = line.split("  ",1)
        if p.startswith("workload/"):
            expected[p] = h
    extra = (audit,"validation/common.py","validation/audit.py","formal/paired_dm.py",
             "formal/paired_summary_dm.py","store_profiles_addr.py","watch.py","interval_health.py")
    result = {k:sha(root/k) for k in sorted(set(expected).union(extra))}
    check(all(result[k]==v for k,v in expected.items()),
          ("changed frozen files",[k for k,v in expected.items() if result[k]!=v]))
    validate_audit(root, audit, arms)
    return result


def verify_live(root):
    for name,target in ((LIB,ELF),("five/torch_npu/lib/libtorch_npu.so",STOCK)):
        h = hashlib.sha256()
        with (root/name).open("rb") as stream:
            for data in iter(lambda: stream.read(1 << 20),b""):
                h.update(data)
        check(h.hexdigest()==target,name)


def load_compare(root):
    import importlib.util
    sys.path.insert(0, str(root.resolve()))
    spec = importlib.util.spec_from_file_location("_addr_compare", root/"compare.py")
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    check(c.ELF == STOCK, "expected original compare.py")
    c.ELF = ELF
    return c


def spread(values):
    return 100 * (max(values) / min(values) - 1)


def read_leg(c, root, name, label, variant, mode, ref):
    """Use a neutral compare key. Legacy letter codes have unrelated switch checks."""
    check(re.fullmatch("[a-z][a-z0-9_]+", name), name)
    path = root/name
    check(not (path/"exclude.json").exists() and not (root/(name+".exclude")).exists(), name)
    c.NAMES["paired"] = variant
    c.ARMS["paired"] = "00000"
    r = c.read_run(root, name, "paired", mode, ref)
    log = path.with_suffix(".log").read_text(encoding="utf8", errors="replace")
    check("POLICY default default 0 6,7" in log and ELF in log and
          "NPU_CKPT_SIDE {" not in log and "NPU_GRAD_BRANCH {" not in log and
          log.count("QMOE_OBSERVER") == (2 if mode == "phase" else 0), ("diagnostics", name))
    side,stage,integer = ARMS[label]
    check(variant=="dm"+label, name)
    lines = log.splitlines()
    for marker in (f"DEMAND {demand(label)}", f"CHECKPOINT_SIDE {side} AUDIT 0 INTEGRAL {integer}",
                   f"EVENT_REUSE {reuse(label)} PROGRESS 0", f"ADDR_CONF INPUT {stage} AUDIT 0",
                   f"variant {variant} 00000 mode {mode}", "POLICY default default 0 6,7"):
        check([s for s in lines if s.startswith(marker.split()[0]+" ")] == [marker],(name,marker))
    check("NPU_STAGE_HIT" not in log and lines.count(f"{ELF}  {LIB}")==1
          and lines.count(f"{STOCK}  five/torch_npu/lib/libtorch_npu.so")==1, ("address settings",name))
    for line in read(root/"frozen.sha256").splitlines():
        h,p = line.split("  ",1)
        check(f"{p}: OK" in lines and (not p.startswith("workload/") or line in lines),(name,p))
    source = CKPT
    for file in ["workload/train.py", "run.sh", "launch.sh"] + (
            [source, f"variant-{variant}.sh", "overlay/sitecustomize.py"] if source else []):
        check(re.search(r"^" + sha(root/file) + r"  (?:/[^ \r\n]*/)?"
                        + re.escape(file) + r"$", log, re.M), (name,file))
    stamps = []
    for suffix in (".before", ".after"):
        data = path.with_suffix(suffix).read_text(encoding="utf8", errors="replace")
        check(data.count("No process in device") == 2 and "DEVICE_BUSY" not in data and
              all(re.search(fr"(?m)^\s*3\s+{i}\s+{i+6}\s+{i+6}\b", data) for i in (0, 1)), (name, suffix))
        stamps.append(data.splitlines()[0])
    check(stamps[0] <= stamps[1], (name, stamps))
    seconds = r["rank_seconds"]
    width = 3 if mode == "profile" else 50
    check(all(0 < t < math.inf for t in seconds), name)
    row = dict(leg=name, arm=label, variant=variant, mode=mode, start=stamps[0], end=stamps[1],
               stage_input=stage, side=side, integer=integer, reuse=reuse(label), demand=demand(label), elf=ELF,
               rank0_s=seconds[0], rank1_s=seconds[1], ms=max(seconds)*1000/width,
               sps=2048*width/max(seconds) if mode == "steady" else None)
    phases, steps = [], []
    for i, rank in enumerate(c.RANKS):
        p = path/rank
        runtime, metrics = load(p/"runtime.json"), load(p/"metrics.json")
        check(runtime["torch"] == "2.10.0+cpu" and runtime["encoder_trainable_parameters"] == 2995716096
              and runtime["num_experts"] == 32 and runtime["top_k"] == 5 and
              runtime["device"] == f"npu:{i}" and metrics["totals"]["samples"] == 1024*width, p)
        libs = runtime["libtorch_npu"]
        check(runtime["torch_npu_file"].endswith("/addr_pkg/torch_npu/__init__.py")
              and list(libs.values()) == [ELF] and
              next(iter(libs)).endswith("/addr_pkg/torch_npu/lib/libtorch_npu.so"), p)
        loss = metrics["last_loss"]
        check(abs(loss-ref.setdefault(("loss", i, width), loss)) <= .001, (name, rank, loss))
        check((p/"phases.json").exists() == (mode == "phase"), p)
        if mode == "profile":
            steps.extend(dict(arm=label, **s) for s in r[rank])
        if mode == "phase":
            x = load(p/"phases.json")
            check(x["warmup"]==10 and x["mode"]=="phase" and x["rank"]==i
                  and x["steps"] == len(x["records"]) == 60 and not x["skipped"] and
                  x["memory"]["expandable"] == 0 and x["env"]["MULTI_STREAM_MEMORY_REUSE"] == "1", p)
            vals = {k: mean(step[k] for step in x["records"][10:]) for k in PHASES}
            check(all(0 <= v < math.inf for v in vals.values()), p)
            phases.append(dict(run=name, arm=label, device=6+i, **vals, **x["memory"]))
    return row, phases, steps


def host_health(root,names,ends=None):
    """Use original completion timestamps recorded on the host, never extraction mtimes."""
    if ends is None:
        ends = {n:[(root/n/f"rank00{i}"/"metrics.json").stat().st_mtime for i in (0,1)] for n in names}
    check(set(names)==set(ends) and all(len(v)==2 for v in ends.values()),"health anchors")
    samples = {(n,str(i)):[] for n in names for i in (0,1)}
    with (root/"health.csv").open(encoding="utf-8-sig",newline="") as f:
        for s in csv.DictReader(f):
            key = (s["run"],s.get("worker"))
            if key in samples and s.get("kernel_ticks"):
                ts = s["local_time"]
                s["t"] = datetime.fromisoformat(ts[:-2]+":"+ts[-2:]).timestamp()
                samples[key].append(s)
    rows, reasons = [], []
    for (n,rank),data in samples.items():
        duration = load(root/n/f"rank00{rank}"/"metrics.json")["synchronized_seconds"]
        end = ends[n][int(rank)]
        take = [s for s in data if end-duration+5 <= s["t"] <= end-5]
        tag = f"{n}/rank{rank}"
        if len(take)<30 or len({s["pid"] for s in take})!=1:
            reasons.append(f"{tag} incomplete host window ({len(take)} samples)")
            continue
        def delta(k):
            return int(take[-1][k])-int(take[0][k])
        faults,io = delta("major_faults"),delta("io_read")
        mib = round(io/1048576,3)
        if min(faults,io)<0 or (faults>=50 and mib>=1):
            reasons.append(f"{tag} host interference ({faults} faults, {io} bytes)")
        rows.append(dict(run=n,rank=rank,end_mtime=end,sec=round(duration,3),n=len(take),
                         start_sample=take[0]["local_time"],end_sample=take[-1]["local_time"],
                         faults=faults,read_MiB=mib,read_bytes=io,D=sum(s["state"]=="D" for s in take)))
    return ends,rows," | ".join(reasons) or None


def assess(key,mode,rows,baseline):
    if "_" in key:
        drift = spread([r["ms"] for r in rows])
    elif mode=="profile":
        return None
    else:
        ctrl, = [r["arm"] for r in rows if r["arm"] in "abc"]
        row, = [r for r in rows if r["arm"]==ctrl]
        drift = 100*abs(row["ms"]/mean(r["ms"] for r in baseline[mode,ctrl])-1)
    if drift>LIMIT:
        return f"{key} control drift {drift:.6f}% exceeds {LIMIT}%"


def reduce_rows(arms,blocks,result,baseline):
    table = {(r["block"],r["arm"]):r for r in result["legs"] if "_" not in r["block"]}
    segments = {(r["run"],r["device"]):r for r in result["phase"]}
    levels = {}
    ctrls = controls(arms)
    for (mode,k), rows in baseline.items():
        if mode!="phase":
            continue
        for dev in (6,7):
            a,b = [segments[t["leg"],dev]["batch"] for t in rows]
            center = mean((a,b))
            for r in result["phase"]:
                if r["arm"]==k and r["device"]==dev:
                    result["control_batch"].append(dict(run=r["run"],arm=k,device=dev,
                        n1=a,n2=b,spread_ms=abs(a-b),spread_pct=spread([a,b]),
                        batch=r["batch"],deviation_pct=100*(r["batch"]/center-1)))
    if "profile2" in blocks:
        for arm in arms:
            for dev in (6, 7):
                rr = [r for r in result["steps"] if r["arm"] == arm and r["device"] == dev]
                check(len(rr) == 6 and [r["step"] for r in rr] == [4, 5, 6]*2, (arm, dev))
                vals = {k: mean(r[k] for r in rr) for k in ("free_ms","stage_ms","computing_ms","nonoverlap_ms")}
                pct = 100*sum(r["free_ms"] for r in rr)/sum(r["stage_ms"] for r in rr)
                levels[arm,dev] = dict(arm=arm, device=dev, steps=6, **vals, free_pct=pct)
                result["levels"].append(levels[arm,dev])
    for a,b in contrasts(arms):
        pair = f"{a}->{b}"
        rows = []
        for i in range(1,5):
            key = f"steady{i}"
            if key not in blocks:
                continue
            order = blocks[key]["order"]
            x,y = table[key,a],table[key,b]
            ratio = y["sps"]/x["sps"]
            rows.append(dict(pair=pair,block=i,order=" ".join(order),forward=order.index(a)<order.index(b),
                             before=x["leg"],after=y["leg"],a_ms=x["ms"],b_ms=y["ms"],
                             a_sps=x["sps"],b_sps=y["sps"],speed=ratio,throughput_pct=100*(ratio-1),
                             saving_pct=100*(1-y["ms"]/x["ms"])))
        result["pairs"].extend(rows)
        if len(rows)!=4:
            continue
        noises = {k:spread([r["ms"] for r in baseline["steady",k]]) for k in ctrls}
        gain = [z["throughput_pct"] for z in rows]
        fw,rv = (median(z["throughput_pct"] for z in rows if z["forward"]==v) for v in (True,False))
        positive = sum(v>0 for v in gain)
        threshold = max(.2,*noises.values())
        timing = min(fw,rv)>0 and positive>=3 and median(gain)>threshold
        clean = None
        direction_review = []
        if "phase2" in blocks:
            clean = True
            forward,reverse = sorted(("phase1","phase2"),
                key=lambda t:blocks[t]["order"].index(a)>blocks[t]["order"].index(b))
            for dev in (6,7):
                for field in PHASES:
                    noise = {k:[segments[r["leg"],dev][field] for r in baseline["phase",k]] for k in ctrls}
                    limit = min(abs(u-v) for u,v in noise.values())
                    x,y = ([segments[table[t,k]["leg"],dev][field] for t in (forward,reverse)] for k in (a,b))
                    delta = mean(x)-mean(y)
                    fwd,rev = x[0]-y[0],x[1]-y[1]
                    ok = max(fwd,rev,delta)<=limit
                    if field=="batch" and not ok:
                        clean = False
                        for direction,diff in (("forward",fwd),("reverse",rev)):
                            if diff>limit:
                                direction_review.append(f"device{dev}_{direction}")
                    result["attribution"].append(dict(pair=pair,device=dev,stage=field,aa1=noise["a"][0],
                        aa2=noise["a"][1],bb1=noise.get("b",[None,None])[0],bb2=noise.get("b",[None,None])[1],
                        cc1=noise.get("c",[None,None])[0],cc2=noise.get("c",[None,None])[1],
                        limit=limit,a=mean(x),b=mean(y),saving=delta,forward_ms=fwd,reverse_ms=rev,within=ok))
        ms0, ms1, s0, s1 = (mean(z[k] for z in rows) for k in ("a_ms","b_ms","a_sps","b_sps"))
        for dev in (6, 7) if levels else ():
            p, q = levels[a,dev], levels[b,dev]
            result["eight"].append(dict(pair=pair, device=dev, a_ms=ms0, b_ms=ms1,
                  time_pct=100*(1-ms1/ms0), a_free=p["free_ms"], a_pct=p["free_pct"],
                  b_free=q["free_ms"], b_pct=q["free_pct"],
                  relative_free_pct=100*(1-q["free_pct"]/p["free_pct"]) if p["free_pct"] else None))
        free = all(levels[b,d]["free_pct"] <= 70 for d in (6, 7)) if levels else None
        speed = median(r["speed"] for r in rows)
        verdict = ("timing_unconfirmed" if not timing else "input_confounded" if clean is False else
                   "incomplete" if clean is None or free is None else
                   "free_limit_failed" if not free else "screen_passed_review_correctness_and_traces")
        result["summary"].append(dict(pair=pair,direction_review=" ".join(direction_review),
                  speed_min=min(x["speed"] for x in rows),speed_max=max(x["speed"] for x in rows),
                  aa_pct=noises["a"],bb_pct=noises.get("b"),cc_pct=noises.get("c"),threshold_pct=threshold,a_ms=ms0,b_ms=ms1,
                  a_sps=s0,b_sps=s1,speed=speed,gain=median(gain),lo=min(gain),hi=max(gain),
                  forward=fw,reverse=rv,positive=positive,timing=timing,attribution=clean,
                  free_limit=free,all_off_reference=(a=="a"),
                  numeric_target_only=(speed>=10 and free) if a=="a" and free is not None else None,
                  verdict=verdict))
    return result


def summarize(root,state,out=None,refs=None):
    arms,group = state["arms"],state["group"]
    blocks = state["blocks"]
    spec = plan(arms)
    check(list(blocks)==list(spec)[:len(blocks)], "manifest order")
    check(pin_files(root,arms,state["audit"])==state["pins"], "source or audit changed")
    c = load_compare(root)
    if refs is None:
        refs = {}
    baseline = {}
    result = {tag:[] for tag in ("legs","steps","phase","levels","pairs","summary","attribution",
                                  "eight","control_batch","health","excluded")}
    for entry in state["attempts"]:
        if entry["status"]=="excluded":
            result["excluded"].append(dict(block=entry["block"],trial=entry["trial"],
                                            legs=" ".join(entry["names"]),reason=entry["reason"]))
    previous = ""
    for key,block in blocks.items():
        mode,order = spec[key]
        check(block["order"]==order and block["names"]==leg_names(group,key,block["trial"],order),key)
        check([a for a in state["attempts"] if a["block"]==key and a["status"]=="accepted"]==[block],key)
        rows = []
        for name,label in zip(block["names"],order):
            leg,phases,steps = read_leg(c,root,name,label,"dm"+label,mode,refs)
            check(leg["start"]>=previous,("non-serial",previous,name))
            previous = leg["end"]
            leg["block"] = key
            rows.append(leg)
            result["legs"].append(leg)
            result["phase"].extend(phases)
            result["steps"].extend(steps)
        reason = assess(key,mode,rows,baseline)
        check(reason is None,reason)
        if mode!="profile":
            check("end_mtime" in block,key)
            _,windows,issue = host_health(root,block["names"],block["end_mtime"])
            check(not issue,issue)
            result["health"].extend(windows)
        if "_" in key:
            baseline[mode,order[0]] = rows
    reduce_rows(arms,blocks,result,baseline)
    for row in result["summary"]:
        print(row["pair"],f"{row['speed']:.6f}x","threshold %",round(row["threshold_pct"],5),
              "timing",row["timing"],"input",row["attribution"],"Free",row["free_limit"],row["verdict"])
    print("Accepted",len(blocks),"blocks, excluded",len(result["excluded"]),"pending",[k for k in spec if k not in blocks])
    if out is not None:
        out.mkdir(exist_ok=True,parents=True)
        for tag,values in result.items():
            if values:
                c.write_csv(out/f"paired_{group}_{tag}.csv",values)
    return result,baseline


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path,default=Path("."))
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    state = load(args.root/manifest_name(args.group))
    check(state["group"]==args.group,args.group)
    summarize(args.root,state,None if args.check_only else args.out)
