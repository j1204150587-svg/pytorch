"""Replay the scratch campaign from the original rank records and arm manifests."""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys

ARMS = {"a": (0,0,0), "b": (1,1,0), "s": (1,1,1)}
GROUPS = {"bs":"bs", "direct":"as"}
CKPT = "overlay/checkpoint_scratch.py"
LIB = "addr_pkg/torch_npu/lib/libtorch_npu.so"
ELF = "d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75"
CHECKPOINT = "01e9ff777eea58792da870f71902aaa567e3c27dd42f1fd09697ef9ee2a69e48"
SCRATCH_SHA256 = "ffbdc0cd93ff4d9b3489c478d7afdfae11d8cbb82d9dd0794e8199e26819a41d"
PROTOCOL_SHA256 = "efaafeadf0f42fad0660d31a7bce50ef77832ddd20d45511b516c6f9a07a0e80"
PHASES = ("batch", "shape", "h2d", "zero", "lookup", "forward", "backward", "dense_step", "table_step")
STOCK = "cc3bf1add132ec7a8fdf8a8950ebed29820d29e04abcad2621ee1b6c97f1fe64"
LIMIT = 2.0
STAGES = ("aa", "steady", "phase", "profile")
EXPECTED = {
    "frozen.sha256": "9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420",
    "scratch.sha256": SCRATCH_SHA256,
    "protocol.sha256": PROTOCOL_SHA256,
    "compare.py": "c4565c51e308a34f22d7a7d66a9efb9de58750c87ed70c63706e8d06f976d9f3",
    "verify.py": "f4fe092b18fb27830859c084bf227ae2e00503c6f302ceb4ef08f057544e8f91",
    "obs/initial.py": "0b7919f49ebee704f9c5127ca2471166e5373bf6042cebb5a8b1f0bbeb1625f5",
    "obs/observe.py": "7787064f26d8e7272ed2136daea7d2d5adfb844c588faa188236bdda04d6c7f8",
    "obs/sitecustomize.py": "566f5394fc327aaefd32e68525cd9bc76d1aea818cfbe20272ccd0851a6c01e5",
    "watch.py": "4432ae5b8b8831fb45381bb0918a98e345e061c80c852b154440b55029dbefa9",
    "interval_health.py": "1b1e14343f054af4781d9fef21caf079a8fe76a515b73e01bbe6777648680c8e",
    "validation/audit.py": "cf367d53d86cc0d240d4e961a2f79d1b5d0cff4223b4f98107275f7ad723484e",
    "validation/common.py": "a0537cfc3502eee17162cd786d308afa277979db2758098f563dc70926b88016",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def read(path):
    return path.read_text(encoding="utf8", errors="replace")


def manifest_name(group):
    check(group in GROUPS, group)
    return f"paired_{group}.json"


def audit_name(arms):
    return "audit_direct.json" if arms == "as" else "audit_scratch.json"


def controls(arms):
    return "a" if arms == "as" else "ab"


def contrasts(arms):
    return [arms]


def plan(arms):
    check(arms in GROUPS.values(), ("invalid contrast", arms))
    blocks = {f"{mode}_{k+k}": (mode, k+k) for k in controls(arms) for mode in ("steady","phase")}
    for mode, count in (("steady",4),("phase",2),("profile",2)):
        for i in range(1,count+1):
            blocks[mode+str(i)] = (mode, arms if i%2 else arms[::-1])
    return blocks


def leg_names(group,key,trial,order):
    prefix = {"steady_aa":"ns","phase_aa":"nf","steady_bb":"bs","phase_bb":"bf"}.get(key)
    if not prefix:
        prefix = {"steady":"s","phase":"f","profile":"p"}[key[:-1]] + key[-1]
    return [f"{prefix}_{group}_{trial}_{j}_{a}" for j,a in enumerate(order,1)]


def validate_audit(report, arms):
    direct = arms == "as"
    first, second = ("va1", "va2") if direct else ("vb1", "vb2")
    names = {first, second, "vs"}
    check(report["elf"] == ELF and report["ckpt"] == CHECKPOINT and
          set(report["legs"]) == set(report["hits"]) == names, "audit source or legs")
    for n, t in report["legs"].items():
        k = n[1]
        d, r, s = ARMS[k]
        check(t["run"] == n and t["mode"] == "audit" and t["arm"] == "sc"+k and t["bits"] == "00000"
              and t["ranks"] == 2 and t["warmup"] == 2 and t["measured"] == 3 and t["skipped"] == [0,0]
              and t["dense_samples_equal"] and t["sampling_complete"] and not t["external_pids_sampled"],
              ("audit", n))
        rows = report["hits"][n]
        check(sorted(x["device"] for x in rows) == [6,7], ("audit ranks", n))
        for x in rows:
            hits = dict(stage=5*r*(x["device"]-6), ready=140*d, replay=140*d, joined=140*d,
                        bound_mark=140*d, unpack_record=8400*d, input_record=700*d,
                        progress_wait=0, progress_record=0, integer_frames=140*s, integer_calls=560*s,
                        integer_input=140*s, integer_join=280*s, integer_wait=140*s, integer_reuse=0,
                        integer_demand_activated=140*s, integer_scratch_write=140*s, integer_scratch_wait=140*s,
                        integer_demand_inactive=0, integer_demand_fallback=0, integer_fallback=0,
                        integer_rebind_fallback=0, integer_unexpected=0)
            for op in ("scatter_add_.default", "empty_like.default", "arange.default", "scatter_.src"):
                hits["integer_op_aten."+op] = 140*s
            check(x["run"] == n and all(x[f] == h for f,h in hits.items())
                  and x["bound_ready"]+x["bound_wait"] == 139*d
                  and x["integer_visits"] >= 560*s and x["integer_scratch_fresh"] >= 140*s,
                  ("audit hits", n, x))
            check(all(v == 0 for key,v in x.items() if key.startswith("integer_") and not s),
                  ("unexpected branch", n))
            if k == "a":
                check(x.get("fallback_disabled") == 140, ("all-off fallback",n))
    comparisons = report["numeric"]
    check(set(comparisons)=={first+"-"+second, first+"-vs", second+"-vs"}, "missing audit pair")
    for key, pair in comparisons.items():
        check(set(pair)=={"0","1"}, key)
        for item in pair.values():
            check(item["reference"] == key.split("-")[0] and 0<=item["loss_max_abs"]<=.001, key)
            for metric in ("logits","grad","updated","dense","lookup"):
                check(0<=item["maxima"][metric]<=(.01 if metric=="logits" else .03), (key,metric))


def check_screen(root):
    for step in ("guard", "audit", "sample", "short"):
        check(read(root/(step+".status")).strip() == "0", step)
    for k in ("b","s"):
        guard = read(root/f"g{k}.log")
        check(all(guard.count(f"SCRATCH_GUARD_OK rank={i} enabled={int(k=='s')}")==1 for i in (0,1)),
              ("guard",k))
    gate = load(root/"refs/screen_level2.json")
    check(not gate["self_test"] and gate["structural_pass"] and not gate["issue_count"]
          and gate["inputs"] == 24 and gate["frames"] == 672 and gate["bs_sb_kernel_union_shorter"],
          "requires clean BS/SB Level2 and shorter kernel union")
    pairs = gate["pairs"]
    check(len(pairs) == 4 and {(p["order"],p["device"]) for p in pairs} ==
          {(o,d) for o in ("BS","SB") for d in (6,7)} and
          all(0 < p["saved_union_ms"] < math.inf for p in pairs), "Level2 card coverage")
    src, = gate["sources"]
    stamps = read(root/"sample.out").splitlines()
    for file, field in (("preview.tgz", "archive_sha256"), ("refs/traces.sha256", "manifest_sha256")):
        check(re.fullmatch("[a-f0-9]{64}", src[field]) and f"{src[field]}  {file}" in stamps,
              ("Level2 capture digest", file))
    with (root/"rescreen/selected.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check([r["order"] for r in rows] == ["BS","SB"], "short order")
    for i, row in enumerate(rows, 1):
        prefix=row["prefix"]
        check(prefix in [p+str(i) for p in "stu"] and row["accepted"]=="1","short selection")
        b, s = (100*max(load(root/f"{prefix}{k}"/rank/"metrics.json")["synchronized_seconds"]
                        for rank in ("rank000", "rank001")) for k in "bs")
        check((float(row["b_ms"]),float(row["s_ms"])) == (b,s)
              and float(row["gain_pct"]) == 100*(b/s-1) > .2, ("short speed", i))


def pin_files(root, arms, audit):
    check(arms in GROUPS.values() and audit == audit_name(arms), audit)
    expected = dict(EXPECTED)
    for table in ("scratch.sha256", "protocol.sha256", "frozen.sha256"):
        check(sha(root/table) == EXPECTED[table], ("unexpected registration", table))
        for line in read(root/table).splitlines():
            h, p = line.split("  ",1)
            if table != "frozen.sha256" or p.startswith("workload/"):
                expected[p] = h
    check(expected.pop(LIB)==ELF and expected[CKPT]==CHECKPOINT
          and all(f"variant-sc{k}.sh" in expected for k in ARMS), "incomplete registration")
    extra = {"store_profiles_addr.py","refs/screen_level2.json","sample.out","short_scratch.csv",
             "guard.status","audit.status","sample.status","short.status","audit_scratch.json",
             "gb.log","gs.log","rescreen/audit_direct.sh",
             "rescreen/paired_sc.py","rescreen/paired_summary_sc.py","rescreen/diag_level0_sc.py",
             "rescreen/audit_direct.py","rescreen/plan.md"}
    names = ["vb1","vb2","vs"]
    if arms=="as":
        extra.update(("paired_bs.json","paired_bs_summary.csv","audit_direct.json"))
        names.extend(("va1","va2"))
    for n in names:
        extra.update(n+ext for ext in (".log",".exit",".devices",".before",".after"))
        for rank in ("rank000","rank001"):
            extra.update(f"{n}/{rank}/{p}" for p in ("metrics.json","runtime.json","deepspeed.json","samples.npz"))
    extra.update(("rescreen/input.sha256","rescreen/clean.py","formal/formal.sha256","formal/plan.md",
                  "rescreen/attempts.csv","rescreen/selected.csv","rescreen/windows.csv","rescreen/times.json"))
    for n in {k.rsplit("-",1)[0] for k in load(root/"rescreen/times.json")}:
        check(re.fullmatch("[stu][12][bs]",n),n)
        extra.update(n+suffix for suffix in (".devices",".exit",".log"))
        extra.update(f"{n}/{rank}/metrics.json" for rank in ("rank000","rank001"))
    result = {k:sha(root/k) for k in sorted(set(expected).union(extra))}
    check(all(result[k]==v for k,v in expected.items()),
          ("changed frozen files",[k for k,v in expected.items() if result[k]!=v]))
    check_screen(root)
    validate_audit(load(root/"audit_scratch.json"), "bs")
    if arms=="as":
        validate_audit(load(root/audit), arms)
        previous = load(root/"paired_bs.json")
        check(previous["group"] == previous["arms"] == "bs" and
              all(result.get(k)==v for k,v in previous["pins"].items()), "different BS files")
        with (root/"paired_bs_summary.csv").open(encoding="utf8", newline="") as f:
            row, = csv.DictReader(f)
        check(row["pair"]=="b->s" and row["verdict"]=="screen_passed_review_correctness_and_traces"
              and all(row[k]=="True" for k in ("timing","attribution","free_limit")),
              "direct requires successful BS")
    return result


def require_prior(root):
    prior = load(root/"paired_bs.json")
    check(prior["group"] == prior["arms"] == "bs", "requires paired_bs.json")
    prior_rows,_ = summarize(root,prior)
    row, = prior_rows["summary"]
    check(row["timing"] and row["attribution"] and row["free_limit"] and
          row["verdict"]=="screen_passed_review_correctness_and_traces", "BS not accepted")
    return prior_rows["legs"][-1]["end"]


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
    side,stage,scratch = ARMS[label]
    check(variant=="sc"+label, name)
    lines = log.splitlines()
    for marker in ("DEMAND 0", f"SCRATCH_CONF {scratch}", f"CHECKPOINT_SIDE {side} AUDIT 0 INTEGRAL 0",
                   "EVENT_REUSE 0 PROGRESS 0", f"ADDR_CONF INPUT {stage} AUDIT 0",
                   f"variant {variant} 00000 mode {mode}", "POLICY default default 0 6,7"):
        check([s for s in lines if s.startswith(marker.split()[0]+" ")] == [marker],(name,marker))
    check("NPU_STAGE_HIT" not in log and lines.count(f"{ELF}  {LIB}")==1
          and lines.count(f"{STOCK}  five/torch_npu/lib/libtorch_npu.so")==1, ("address settings",name))
    for line in read(root/"frozen.sha256").splitlines():
        h,p = line.split("  ",1)
        check(f"{p}: OK" in lines and (not p.startswith("workload/") or line in lines),(name,p))
    for entry in read(root/"scratch.sha256").splitlines():
        check(entry.split("  ",1)[1]+": OK" in lines, (name,entry))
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
               stage_input=stage, side=side, bound=side*2, scratch=scratch, integer=0, reuse=0, demand=0, elf=ELF,
               rank0_s=seconds[0], rank1_s=seconds[1], ms=max(seconds)*1000/width,
               sps=2048*width/max(seconds) if mode == "steady" else None)
    phases, steps = [], []
    for i, rank in enumerate(c.RANKS):
        p = path/rank
        runtime, metrics = load(p/"runtime.json"), load(p/"metrics.json")
        check(runtime["torch"] == "2.10.0+cpu" and runtime["encoder_trainable_parameters"] == 2995716096
              and runtime["num_experts"] == 32 and runtime["top_k"] == 5 and
              runtime["device"] == f"npu:{i}" and metrics["totals"]["samples"] == 1024*width, p)
        check(runtime["torch_npu"] == "2.10.0.post6+git38e483e.hstu5.default1" and
              runtime["deepspeed"] == "0.19.3" and runtime["encoder_layers"] == 28 and
              load(p/"deepspeed.json") == load(root/"workload/configs/deepspeed_zero1_bf16.json"), p)
        libs = runtime["libtorch_npu"]
        check(runtime["torch_npu_file"].endswith("/addr_pkg/torch_npu/__init__.py")
              and list(libs.values()) == [ELF] and
              next(iter(libs)).endswith("/addr_pkg/torch_npu/lib/libtorch_npu.so"), p)
        loss = metrics["last_loss"]
        check(abs(loss-ref.setdefault(("loss", i, width), loss)) <= .001, (name, rank, loss))
        check((p/"phases.json").exists() == (mode == "phase"), p)
        if mode == "profile":
            [info] = p.rglob(f"profiler_info_{i}.json")
            config = load(info)["config"]
            schedule = config["common_config"]["schedule"]
            check(config["experimental_config"]["_profiler_level"] == "Level0"
                  and [schedule[k] for k in ("wait","active","warmup","repeat","skip_first")] == [3,3,0,1,0],
                  ("profile config",info))
            steps.extend(dict(arm=label, **s) for s in r[rank])
        if mode == "phase":
            x = load(p/"phases.json")
            check(x["warmup"]==10 and x["mode"]=="phase" and x["rank"]==i
                  and x["steps"] == len(x["records"]) == 60 and not x["skipped"] and
                  x["memory"]["expandable"] == 0 and x["env"]["MULTI_STREAM_MEMORY_REUSE"] == "1", p)
            for record in x["records"][10:]:
                check(all(math.isfinite(record[k]) and record[k]>=0 for k in PHASES)
                      and abs(sum(record[k] for k in PHASES)-(record["end_ns"]-record["begin_ns"])/1e6)<1e-6,
                      ("invalid phase window", p))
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
        if min(faults,io)<0 or (faults>=50 and io>=1048576):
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
        ctrl, = [r["arm"] for r in rows if r["arm"] in "ab"]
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
                  aa_pct=noises["a"],bb_pct=noises.get("b"),threshold_pct=threshold,a_ms=ms0,b_ms=ms1,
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
    check(GROUPS[group] == arms and state["retries"] == 2, "group or retry budget changed")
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
    previous = require_prior(root) if group == "direct" else ""
    for key,block in blocks.items():
        mode,order = spec[key]
        check(block["order"]==order and block["names"]==leg_names(group,key,block["trial"],order),key)
        attempts = [x for x in state["attempts"] if x["block"]==key]
        check(1<=block["trial"]<=1+state["retries"] and len(attempts)==block["trial"]
              and all(x["trial"]==i and x["order"]==order and x["names"]==leg_names(group,key,i,order)
                      and x["status"]==("accepted" if i==len(attempts) else "excluded")
                      for i,x in enumerate(attempts,1)), ("retry history", key))
        check([a for a in state["attempts"] if a["block"]==key and a["status"]=="accepted"]==[block],key)
        rows = []
        for name,label in zip(block["names"],order):
            leg,phases,steps = read_leg(c,root,name,label,"sc"+label,mode,refs)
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
        if "phase1" in blocks:
            check(row["timing"], "phase after timing failure")
        if "profile1" in blocks:
            check(row["attribution"], "formal Level0 after attribution failure")
        print(row["pair"],f"{row['speed']:.6f}x","threshold %",round(row["threshold_pct"],5),
              "timing",row["timing"],"input",row["attribution"],"Free",row["free_limit"],row["verdict"])
    print("Accepted",len(blocks),"blocks, excluded",len(result["excluded"]),"pending",[k for k in spec if k not in blocks])
    if out is not None:
        out.mkdir(exist_ok=True,parents=True)
        for tag,values in result.items():
            if values:
                c.write_csv(out/f"paired_{group}_{tag}.csv",values)
    return result,baseline


def compare_csv(root, group, tables):
    """Recreate CSV bytes in memory and detect extra, missing or drifted outputs."""
    matched = 0
    for label, rows in tables.items():
        path = root/f"paired_{group}_{label}.csv"
        if not rows:
            check(not path.exists(), ("unexpected CSV", path))
            continue
        text = io.StringIO()
        writer = csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        check(text.getvalue().encode("utf8")==path.read_bytes(), ("CSV drift", path))
        matched += 1
    print("CSV replay matches", matched, "tables")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=tuple(GROUPS))
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    state = load(args.root/manifest_name(args.group))
    check(state["group"]==args.group,args.group)
    check((args.check_only and args.out is None) or
          (not args.check_only and args.out is not None and args.out.resolve()!=args.root.resolve()),
          "choose --check-only or give a new --out directory for replay")
    rows, _ = summarize(args.root,state,args.out)
    if args.check_only:
        compare_csv(args.root,args.group,rows)
