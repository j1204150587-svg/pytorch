"""Replay the independently screened, PREFIX F campaign from the original rank records and arm manifests."""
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

ARMS = {"a":(0,0,0), "b":(1,1,0), "f":(1,1,1), "o":(0,0,1), "d":(1,0,1)}
GROUPS = {"bf":"bf", "direct":"af", "solo":"ao", "dp":"ad"}
PRIOR = {"direct":("bf",), "solo":("bf","direct"), "dp":("bf","direct")}
PASS = "screen_passed_review_correctness_and_traces"
CKPT = "overlay/checkpoint_scratch.py"
LIB = "addr_pkg/torch_npu/lib/libtorch_npu.so"
ELF = "d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75"
CHECKPOINT = "528f068bd3056b880b0f310bc307ca4a93b4a4d935a525354b4780337dadd49e"
SCRATCH_SHA256 = "014ff0ac72c12520665c317d990388a092157aabf5393c9734691ba326739b9d"
PROTOCOL_SHA256 = "f06f79e8dc459e3e9bda5deb2dc9e7f2ef81e8ac7363b03c2eb87a16c030631f"
PHASES = ("batch", "shape", "h2d", "zero", "lookup", "forward", "backward", "dense_step", "table_step")
STOCK = "cc3bf1add132ec7a8fdf8a8950ebed29820d29e04abcad2621ee1b6c97f1fe64"
LIMIT = 2.0
STAGES = ("aa", "steady", "phase", "profile")
EXPECTED = {
    "hits.csv": "d5e0efdab86c83add9e926d7c929aa4f459ddbc361990ff2cadbffde0dfc5acf",
    "numeric.csv": "20c26557b2522a70ffa5415643b92bb5ed68c4c6bd5b0e1ada3b8137ee6b750a",
    "audit_scratch.json": "bbaf5bf57bf9065c589d2338c1535bad59e85a2758093178a0fc9e8a13be833c",
    "refs/prefix_check.json": "37379253bd62a9a9ceb18dcbc8d6ae73cd81fb50207e807ec1be4332e79238cf",
    "rescreen/input.sha256": "9568dcab5b5d3576625eeeb81d1cddbb9a088cc603e533399a62e8d956b35c71",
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


def group_for(arms):
    name, = (g for g,pair in GROUPS.items() if pair==arms)
    return name


def audit_name(arms):
    return "audit_scratch.json" if arms=="bf" else f"audit_{group_for(arms)}.json"


def controls(arms):
    return "ab" if arms=="bf" else "a"


def contrasts(arms):
    return [arms]


def plan(arms):
    check(arms in GROUPS.values(), ("invalid contrast", arms))
    blocks = {f"steady_{k+k}": ("steady", k+k) for k in controls(arms)}
    # Two independent phase self-pairs per control, AABB then AABB for BF.
    for wave in ("","2"):
        for k in controls(arms):
            blocks[f"phase_{k+k}{wave}"] = ("phase", k+k)
    for mode, count in (("steady",4),("phase",4),("profile",2)):
        for i in range(1,count+1):
            blocks[mode+str(i)] = (mode, arms if i%2 else arms[::-1])
    return blocks


def leg_names(group,key,trial,order):
    prefix = {"steady_aa":"ns","phase_aa":"nf","steady_bb":"bs","phase_bb":"bf",
              "phase_aa2":"nf2","phase_bb2":"bf2"}.get(key)
    if not prefix:
        prefix = {"steady":"s","phase":"f","profile":"p"}[key[:-1]] + key[-1]
    return [f"{prefix}_{group}_{trial}_{j}_{a}" for j,a in enumerate(order,1)]


def audit_legs(arms):
    if arms=="bf":
        return ["vb1","vf","vb2"]
    if arms=="af":
        return ["va1","va2","vf","vf2"]
    return ["va1","va2",f"v{arms[1]}1",f"v{arms[1]}2"]


def validate_audit(report, arms):
    names = set(audit_legs(arms))
    check(report["elf"] == ELF and report["ckpt"] == CHECKPOINT and
          set(report["legs"]) == set(report["hits"]) == names, "audit source or legs")
    for n, t in report["legs"].items():
        k = n[1]
        d, r, prefix = ARMS[k]
        check(t["run"] == n and t["mode"] == "audit" and t["arm"] == "sc"+k and t["bits"] == "00000"
              and t["ranks"] == 2 and t["warmup"] == 2 and t["measured"] == 3 and t["skipped"] == [0,0]
              and t["dense_samples_equal"] and t["sampling_complete"] and not t["external_pids_sampled"],
              ("audit", n))
        rows = report["hits"][n]
        check(sorted(x["device"] for x in rows) == [6,7], ("audit ranks", n))
        for x in rows:

            full = (1 << 140) - 1
            later = full ^ ((1 << 28) - 1)
            cases = ({"full":(full,full,full), "partial":(full,later,later),
                      "fallback":(later,later,later)} if prefix else {"off":(0,0,0)})
            masks = tuple(x[k + "_mask"] for k in ("factory1","factory2","write"))
            check(x["first"] in cases and masks == tuple(hex(v) for v in cases[x["first"]]),
                  ("audit masks",n,x["device"],x["first"],masks))
            one,two,writes = (bin(v).count("1") for v in cases[x["first"]])
            marks = x["integer_prefix_mark"]
            check(marks in ({112,140} if prefix else {0}) and marks>=one, ("mark",n,marks))
            hits = dict(stage=5*r*(x["device"]-6), ready=140*d, replay=140*d, joined=140*d,
                        bound_mark=140*d, unpack_record=8400*d, input_record=700*d,
                        progress_wait=0, progress_record=0, integer_frames=140*prefix,
                        integer_demand_activated=140*prefix, integer_scratch_write=0, integer_scratch_wait=0,
                        integer_calls=0, integer_input=0, integer_join=0, integer_wait=0, integer_reuse=0,
                        integer_retired=0, integer_epoch_advance=0, integer_epoch_covered=0, integer_ready=0,
                        integer_demand_inactive=0, integer_demand_fallback=0, integer_fallback=0,
                        integer_rebind_fallback=0, integer_unexpected=0, integer_prefix_unexpected=0,
                        integer_prefix_capacity=0, integer_private_capacity=0, integer_prefix_mark=marks,
                        integer_prefix_armed=marks, integer_prefix_wait=one, integer_prefix_join=one,
                        integer_prefix_factory=one+two, integer_prefix_input=one+two,
                        integer_prefix_write=writes)
            for op,value in (("new_zeros.default",two),("ones_like.default",one),
                             ("scatter_add_.default",writes)):
                hits["integer_prefix_op_aten."+op] = value
            check(x["run"]==n and all(x[f]==h for f,h in hits.items())
                  and min(x["bound_ready"], x["bound_wait"])>=0 and x["bound_ready"]+x["bound_wait"]==139*d
                  and x["integer_visits"]>=420*prefix, ("audit hits",n,x))
            check(all(v==0 for key,v in x.items() if key.startswith("integer_") and
                      (not prefix or key not in hits and key not in ("integer_visits","integer_alias"))),
                  ("unexpected branch",n))
            check(x.get("fallback_disabled",0)==140*(1-d), ("disabled replay",n))
    comparisons = report["numeric"]
    check(len(comparisons)==len(names)*(len(names)-1)//2 and {frozenset(key.split("-")) for key in comparisons} ==
          {frozenset((i,j)) for i in names for j in names if i!=j}, "missing audit pair")
    for key, pair in comparisons.items():
        check(set(pair)=={"0","1"}, key)
        for item in pair.values():
            check(item["reference"]==key.split("-")[0] and 0<=item["loss_max_abs"]<=.001,key)
            for metric in ("logits","grad","updated","dense","lookup"):
                check(0<=item["maxima"][metric]<=(.01 if metric=="logits" else .03), (key,metric))


def check_screen(root):
    for step in ("guard", "audit"):
        check(read(root/(step+".status")).strip()=="0",step)
    for k in "bf":
        guard = read(root/f"g{k}.log")
        check(all(guard.count(f"PREFIX_GUARD_OK rank={i} arm={k}")==1 for i in (0,1)),("guard",k))
    gate = load(root/"refs/prefix_check.json")
    runs = ["db","df","d2f","d2b"]
    check(gate["runs"]==runs and not gate["self_test"] and gate["structural_pass"] and not gate["issue_count"]
          and gate["inputs"]==24 and gate["frames"]==672 and gate["pair"]=="bf" and gate["device_gate_pass"]
          and gate["both_orders_union_saved_gt_7_6ms"] and gate["both_orders_early_shorter"],
          "requires clean independent BF/FB Level2 and shorter early window and kernel union")
    pairs = gate["pairs"]
    check(len(pairs)==4 and {(p["order"],p["device"]) for p in pairs} ==
          {(o,d) for o in ("BF","FB") for d in (6,7)} and
          all(7.6 < p["saved_union_ms"] < math.inf and 0 < p["saved_early_ms"] < math.inf for p in pairs), "Level2 card coverage")
    src, = gate["sources"]
    stamps = read(root/"sample.out").splitlines()
    for file, field in (("preview.tgz","archive_sha256"), ("refs/traces.sha256","manifest_sha256")):
        check(re.fullmatch("[a-f0-9]{64}",src[field]) and f"{src[field]}  {file}" in stamps,
              ("Level2 capture digest",file))
    table = root/"refs/traces.sha256"
    check(src["manifest_sha256"]==sha(table),"changed Level2 inputs")
    entries = [line.split("  ",1) for line in read(table).splitlines()]
    want = {(n,rank,f) for n in runs for rank in ("rank000","rank001")
            for f in ("step_trace_time.csv","kernel_details.csv","trace_view.json")}
    check(len(entries)==24 and all(re.fullmatch("[a-f0-9]{64}",h) for h,_ in entries) and
          {(p.split("/")[0],p.split("/")[1],p.split("/")[-1]) for h,p in entries}==want,
          "Level2 run inventory")
    with (root/"rescreen/selected.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    with (root/"rescreen/attempts.csv").open(encoding="utf-8-sig",newline="") as f:
        trials = list(csv.DictReader(f))
    check([r["order"] for r in rows]==["BF","FB"],"short order")
    for i,row in enumerate(rows,1):
        ordered = [r for r in trials if r["order"]==row["order"]]
        check(1<=len(ordered)<=3 and ordered[-1]==row and row["accepted"]=="1" and
              all(r["trial"]==str(j) and r["prefix"]=="stu"[j]+str(i) and
                  r["accepted"]==str(int(j+1==len(ordered))) for j,r in enumerate(ordered)),
              "short selection")
        prefix = row["prefix"]
        b,s = (100*max(load(root/f"{prefix}{k}"/rank/"metrics.json")["synchronized_seconds"]
                       for rank in ("rank000","rank001")) for k in "bf")
        check((float(row["b_ms"]),float(row["f_ms"]))==(b,s) and
              float(row["gain_pct"])==100*(b/s-1)>.2,("short speed",i))


def pin_files(root, arms, audit):
    check(arms in GROUPS.values() and audit==audit_name(arms),audit)
    group = group_for(arms)
    expected = dict(EXPECTED)
    for table in ("scratch.sha256","protocol.sha256","frozen.sha256"):
        check(sha(root/table)==EXPECTED[table], ("unexpected registration",table))
        for line in read(root/table).splitlines():
            h,p = line.split("  ",1)
            if table!="frozen.sha256" or p.startswith("workload/"):
                check(expected.setdefault(p,h)==h,("conflicting files",p))
    check(expected.pop(LIB)==ELF and expected[CKPT]==CHECKPOINT and
          all(f"variant-sc{k}.sh" in expected for k in "bf"),"incomplete registration")
    extra = {"guard.status","audit.status","hits.csv","numeric.csv","gb.log","gf.log","audit_scratch.json",
             "refs/traces.sha256","refs/prefix_check.json","sample.out","rescreen/attempts.csv",
             "rescreen/selected.csv","rescreen/windows.csv","rescreen/times.json"}
    tables = ["confirm/input.sha256"]
    names = set(audit_legs("bf"))
    if group!="bf":
        names.update(audit_legs("af"))
        extra.update(("paired_bf.json","paired_bf_summary.csv","audit_direct.json"))
    if group in ("solo","dp"):
        names.update(audit_legs(arms))
        tables.append("confirm/supplement.sha256")
        extra.update(("paired_direct.json","paired_direct_summary.csv",audit,f"confirm/{group}_trigger.json"))
        check_trigger(root,group)
    for table in tables:
        extra.add(table)
        for line in read(root/table).splitlines():
            h,p = line.split("  ",1)
            check(re.fullmatch(r"(?:(?:confirm|rescreen)/)?[A-Za-z0-9_.-]+",p) and expected.setdefault(p,h)==h,p)
    check(all("confirm/"+n in expected for n in ("plan.md","paired_sc.py","paired_summary_sc.py",
          "diag_level0_sc.py","audit_direct.sh","audit_direct.py","test_sc.py","supplement.sha256",
          "variant-sca.sh","variant-sco.sh","variant-scd.sh")) and
          all(n in expected for n in ("variant-sca.sh","rescreen/clean.py","rescreen/input.sha256")) and
          expected["variant-sca.sh"] == expected["confirm/variant-sca.sh"], "missing registration")
    if group in ("solo","dp"):
        check(all(expected[f"variant-sc{k}.sh"]==expected[f"confirm/variant-sc{k}.sh"] for k in "od"),"missing supplemental arm")
    for n in names:
        extra.update(n+ext for ext in (".log",".exit",".devices",".before",".after"))
        for rank in ("rank000","rank001"):
            extra.update(f"{n}/{rank}/{p}" for p in ("metrics.json","runtime.json","deepspeed.json","samples.npz"))
    for n in {k.rsplit("-",1)[0] for k in load(root/"rescreen/times.json")}:
        check(re.fullmatch("[stu][12][bf]",n),n)
        extra.update(n+suffix for suffix in (".devices",".exit",".log"))
        extra.update(f"{n}/{rank}/{p}" for rank in ("rank000","rank001")
                     for p in ("metrics.json","runtime.json","deepspeed.json"))
    result = {k:sha(root/k) for k in sorted(set(expected).union(extra))}
    check(all(result[k]==v for k,v in expected.items()),
          ("changed frozen files",[k for k,v in expected.items() if result[k]!=v]))
    check_screen(root)
    validate_audit(load(root/"audit_scratch.json"),"bf")
    for g in PRIOR.get(group,()):
        prev = load(root/manifest_name(g))
        check(prev["group"]==g and prev["arms"]==GROUPS[g] and
              all(result.get(k)==v for k,v in prev["pins"].items()),("different files",g))
        with (root/f"paired_{g}_summary.csv").open(encoding="utf8",newline="") as f:
            row, = csv.DictReader(f)
        check(row["pair"]=="->".join(GROUPS[g]) and row["verdict"]==PASS and
              all(row[k]=="True" for k in ("timing","attribution","free_limit")), ("prior not accepted",g))
    if group!="bf":
        validate_audit(load(root/audit),arms)
    return result


def check_trigger(root,group):
    check(group in ("solo","dp"),group)
    item = load(root/f"confirm/{group}_trigger.json")
    check(item["group"]==group and item["arm"]=="sc"+GROUPS[group][1] and
          item["direct_sha256"]==sha(root/"paired_direct.json") and
          item["direct_summary_sha256"]==sha(root/"paired_direct_summary.csv") and
          item["evidence"].strip() and item["mechanism"].strip() and item["falsifier"].strip(),
          ("missing independent rationale",group))


def require_prior(root,group="direct"):
    g = PRIOR[group][-1]
    prior = load(root/manifest_name(g))
    check(prior["group"]==g and prior["arms"]==GROUPS[g], ("requires group",g))
    prior_rows,_ = summarize(root,prior)
    row, = prior_rows["summary"]
    check(row["timing"] and row["attribution"] and row["free_limit"] and row["verdict"]==PASS,
          ("not eligible",g))
    compare_csv(root,g,prior_rows)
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
    side,stage,prefix = ARMS[label]
    check(variant=="sc"+label, name)
    lines = log.splitlines()
    for marker in ("DEMAND 0", "EPOCH_CONF 0", "SCRATCH_CONF 0", "RETIRE_CONF 0", "FIRST_NODE 0", "PRIVATE_CONF 0", f"PREFIX_CONF {prefix}", f"CHECKPOINT_SIDE {side} AUDIT 0 INTEGRAL 0",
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
               stage_input=stage, side=side, bound=side*2, private=0, prefix=prefix, scratch=0, retire=0, first_node=0, epoch=0, integer=0, reuse=0, demand=0, elf=ELF,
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
        if any(a["t"]>=b["t"] or any(int(a[k])>int(b[k]) for k in ("major_faults","io_read"))
               for a,b in zip(take,take[1:])):
            reasons.append(f"{tag} host samples not monotonic")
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
            values = [segments[t["leg"],dev]["batch"] for t in rows]
            check(len(values) in (2,4) and min(values)>0,"invalid phase controls")
            center = mean(values)
            priors = {"n"+str(i):v for i,v in enumerate(values+[None]*(4-len(values)),1)}
            for r in result["phase"]:
                if r["arm"]==k and r["device"]==dev:
                    result["control_batch"].append(dict(run=r["run"],arm=k,device=dev,
                        **priors,spread_ms=max(values)-min(values),spread_pct=spread(values),
                        first2_ms=abs(values[0]-values[1]),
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
        first_two = original_rule = None
        if "phase4" in blocks:
            clean = first_two = original_rule = True
            for dev in (6,7):
                for field in PHASES:
                    noise = {k:[segments[z["leg"],dev][field] for z in baseline["phase",k]] for k in ctrls}
                    check(all(len(v)==4 for v in noise.values()),"four predeclared phase priors required")
                    limit = min(max(v)-min(v) for v in noise.values())
                    reference = min(abs(v[0]-v[1]) for v in noise.values())
                    xs,ys,forward,reverse = [],[],[],[]
                    for i in range(1,5):
                        key = f"phase{i}"
                        order = blocks[key]["order"]
                        left,right = (table[key,k]["leg"] for k in (a,b))
                        x,y = (segments[n,dev][field] for n in (left,right))
                        xs.append(x)
                        ys.append(y)
                        (forward if order==arms else reverse).append(x-y)
                        result["phase_pairs"].append(dict(pair=pair,device=dev,stage=field,block=i,
                            order=order,forward=order==arms,before=left,after=right,a=x,b=y,saving=x-y,
                            limit=limit,within=x-y<=limit,first2_limit=reference,first2_within=x-y<=reference))
                    check(len(forward)==len(reverse)==2,"missing phase direction")
                    fwd,rev = mean(forward),mean(reverse)
                    delta = mean(forward+reverse)
                    ok = max(fwd,rev,delta)<=limit
                    first_ok = max(fwd,rev,delta)<=reference
                    original_ok = max(forward[0],reverse[0],mean((forward[0],reverse[0])))<=reference
                    if field=="batch":
                        clean = clean and ok
                        first_two = first_two and first_ok
                        original_rule = original_rule and original_ok
                        for direction,diff in (("forward",fwd),("reverse",rev),("overall",delta)):
                            if diff>limit:
                                direction_review.append(f"device{dev}_{direction}")
                    priors = {k+k+str(j):val for k in "ab"
                              for j,val in enumerate(noise.get(k,[None]*4),1)}
                    result["attribution"].append(dict(pair=pair,device=dev,stage=field,**priors,
                        limit=limit,a=mean(xs),b=mean(ys),saving=delta,forward_ms=fwd,reverse_ms=rev,
                        within=ok,first2_limit=reference,first2_within=first_ok,
                        first2_pairs_within=original_ok))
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
                  first2_attribution=first_two,first2_pairs_attribution=original_rule,
                  free_limit=free,all_off_reference=(a=="a"),
                  numeric_target_only=(speed>=10 and free) if arms=="af" and free is not None else None,
                  verdict=verdict))
    return result


def summarize(root,state,out=None,refs=None):
    arms,group = state["arms"],state["group"]
    blocks = state["blocks"]
    spec = plan(arms)
    check(GROUPS[group] == arms and state["retries"] == 2, "group or retry budget changed")
    check(list(blocks)==list(spec)[:len(blocks)], "manifest order")
    check(pin_files(root,arms,state["audit"])==state["pins"], "source or audit changed")
    ordered = []
    for key,(mode,order) in spec.items():
        if key not in blocks and key!=next((k for k in spec if k not in blocks),None):
            continue
        entries = [x for x in state["attempts"] if x["block"]==key]
        check(len(entries)<=3,("retry budget",key))
        for i,x in enumerate(entries,1):
            accepted = key in blocks and i==len(entries)
            check(x["trial"]==i and x["order"]==order and x["names"]==leg_names(group,key,i,order)
                  and (x==blocks[key] and x["status"]=="accepted" if accepted
                       else x["status"]=="excluded" and x.get("reason")),("attempt",key,i))
        ordered.extend(entries)
    check(ordered==state["attempts"],"missing or reordered trials")
    c = load_compare(root)
    if refs is None:
        refs = {}
    baseline = {}
    result = {tag:[] for tag in ("legs","steps","phase","levels","pairs","summary","attribution",
                                  "eight","control_batch","phase_pairs","health","excluded")}
    for entry in state["attempts"]:
        if entry["status"]=="excluded":
            for n in entry["names"]:
                marker = root/n/"exclude.json"
                if marker.exists():
                    check(load(marker)==entry,("exclusion marker",n))
            result["excluded"].append(dict(block=entry["block"],trial=entry["trial"],
                                            legs=" ".join(entry["names"]),reason=entry["reason"]))
    previous = require_prior(root,group) if group!="bf" else ""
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
            baseline.setdefault((mode,order[0]),[]).extend(rows)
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
        verdict, = rows["summary"]
        check(verdict["verdict"]!="incomplete", "unfinished group")
        check(all(e["block"] in state["blocks"] for e in state["attempts"]), "unfinished attempts")
        compare_csv(args.root,args.group,rows)
