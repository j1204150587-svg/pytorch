"""Verify and replay a Qwen3 epoch archive without loading a module from evidence/.

From the epoch root (Python 3.11+ with NumPy):
    python -I -B -X utf8 replay_epoch.py --archives-sha256 HEX

Use the externally recorded SHA-256 of archives.sha256. Additional independent
pins --manifest-sha256 and --bs-manifest-sha256 refer to refs/traces.sha256
and bs_l2/inputs.sha256. The existing unpack_verified.py receipt is checked
if present. With no evidence/ folder the lightweight files are unpacked into
a disposable directory instead. No training, shell or live launch paths run.
Level2 timeline analysis is separate. This compares its named input digests.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import ModuleType

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
UNPACK = "d15f2c3e1f9bc19d47ea335f2f7b55f40610579be8bdaf06aa2e936b67a8c18d"
CONFIRM = "7f4d3a09cbe4afc885837f2dd911961f8efdfd3af3dc1e4c44b2b888ff952301"
TABLES = {
    "pinned.sha256": "d3240800f1877c57d1930e83916c2821031083cfbcc3f296d9827beaa8965992",
    "scratch.sha256": "434ec4e6be4672a605c667e2bd70c61cde44b5004b1bd3cc23f4bb3b9e60b907",
    "protocol.sha256": "5f51c28a39ca1cb5f2a7c00ad85ab409066b6d65dedad6932ab217b15d5b6af3",
    "frozen.sha256": "9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420",
    "rescreen/input.sha256": "b18037e06db2b70a06dd8620d062c6ab8781529eae3a337edb158bf813a05586",
}
HELPERS = {
    "obs/initial.py": "0b7919f49ebee704f9c5127ca2471166e5373bf6042cebb5a8b1f0bbeb1625f5",
    "obs/observe.py": "7787064f26d8e7272ed2136daea7d2d5adfb844c588faa188236bdda04d6c7f8",
    "obs/sitecustomize.py": "566f5394fc327aaefd32e68525cd9bc76d1aea818cfbe20272ccd0851a6c01e5",
    "interval_health.py": "1b1e14343f054af4781d9fef21caf079a8fe76a515b73e01bbe6777648680c8e",
}
EXTRA = {
    "start.sh": "a5bb8e2c19716d9b18915ad0123ca6290c1383e1e6e0256d4ee49c19297ebb34",
    "test_short.sh": "3bdcf10b4e4f9619520c1edaf939552bce0c7f080f48facee98aedcb9c5b3a1f",
    "sample_bs.sh": "e6b9da20fdf43eed4592357d1c8238e64db87ac1d065c1b4f302ccd1f074e4cb",
    "short_bs.sh": "d8bc1dff378354085fb4f87967d7d7ed854875cd789f51c76fcc8fd66d0e13fc",
    "safety_plan.md": "14b5dba27d09fa56bff3de72f6e7f33e791fb9abe42cce74531b40b8c9f7d3c7",
    "bs_l2/sample.sh": "64e367499c13c5e324962399db5873d76ad6155e232601444a362bd1f7867865",
}
OMIT = {"weights/config.json", "weights/model.safetensors", "five/torch_npu/lib/libtorch_npu.so",
        "addr_pkg/torch_npu/lib/libtorch_npu.so"}
ST = ("ds","dt","d2t","d2s")
BS = ("cdb","cds","cd2s","cd2b")
PMU = ("m1s","m1t","m2t","m2s")
AUDIT = ("vb","vs1","vt","vs2")
PASS = "screen_passed_review_correctness_and_traces"
TERMINAL = {"timing_unconfirmed":"steady4", "input_confounded":"phase4",
            "free_limit_failed":"profile2", PASS:"profile2"}
UNMEASURED = "not_measured"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def module(path, pin):
    """Check the very bytes to compile. Never consult a cache or the import path."""
    code = path.read_bytes()
    check(hashlib.sha256(code).hexdigest()==pin, f"Changed reference code: {path}")
    obj = ModuleType("trusted_"+path.stem)
    obj.__file__ = str(path)
    exec(compile(code,str(path),"exec"),obj.__dict__)
    return obj


def load(path):
    return json.loads(path.read_bytes())


def canonical(path):
    obj = load(path)
    check(path.read_bytes()==(json.dumps(obj,indent=2,allow_nan=False)+"\n").encode(),
          f"Noncanonical state or duplicate key: {path.name}")
    return obj


def evidence(u, root, tmp, pin):
    # Replay the authenticated reader on both archives. It verifies all tar
    # members (even when raw traces are not extracted) and both inner tables.
    ev = root/"evidence"
    existing = ev.exists()
    if not existing:
        ev = u.absolute(tmp/"unpacked")
        ev.mkdir()
    reader = u.Reader(root, None if existing else ev, False, 256<<30)
    report = reader.run(pin)
    check(not report["incomplete"], ("incomplete runs",report["incomplete"]))
    extracted = False
    if existing:
        receipt = load(ev/u.REPORT)
        extracted = receipt["archives"]["traces.tgz"]["extracted"]
        check(isinstance(extracted,bool), "Bad raw extraction flag")
        report["archives"]["traces.tgz"]["extracted"] = extracted
        report["archives"]["results.tgz"]["extracted"] = True
        check(receipt==report,"Extraction receipt mismatch")
    paths = {}
    tables = []
    for table in ("results.sha256","traces.sha256"):
        raw = reader.tables[table]
        check(raw==(ev/table).read_bytes(), f"Extracted {table} changed")
        entries = u.manifest(raw,table)
        tables.append(entries)
        for name,h in entries.items():
            file = ev/report["path_map"].get(name,name)
            if table=="results.sha256" or extracted or file.exists():
                check(digest(file)==h, f"Changed extracted file: {name}")
            if table=="results.sha256":
                paths[name] = file
    return paths,tables[0],tables[1]


def sources(u, files, work):
    """Independently pin every executable input, including old runner helpers."""
    tables = dict(TABLES)
    if "confirm/input.sha256" in files:
        tables["confirm/input.sha256"] = CONFIRM
    elif "confirm/short.sha256" in files:
        tables["confirm/short.sha256"] = "c0147ead939bd8b895ad02d2d5205169e7810472390008d8182c8f1210ff4ddf"
    pins = {**tables,**HELPERS,**{k:v for k,v in EXTRA.items() if k in files}}
    for table,h in tables.items():
        check(digest(files[table])==h,f"Registration changed: {table}")
        for name,pin in u.manifest(files[table].read_bytes(),table).items():
            check(pins.setdefault(name,pin)==pin,f"Conflicting source: {name}")
    if "confirm/supplement.sha256" in pins:
        table = "confirm/supplement.sha256"
        check(digest(files[table])==pins[table],table)
        variants = u.manifest(files[table].read_bytes(),table)
        check(set(variants)=={"variant-sco.sh","variant-scd.sh"},"Unknown supplemental arms")
        for name,h in variants.items():
            check(h==pins["confirm/"+name],name)
            if name in files:
                pins[name] = h
    # Only the PMU library was built on the device host. It is never loaded.
    table = "probe/pmu.sha256"
    pmu = u.manifest(files[table].read_bytes(),table)
    check(set(pmu)=={"plan.md","pmu.sh","cpu.py","probe/self.c","probe/self.so",
                     "probe/measure.py","probe/sitecustomize.py"} and
          all(h==pins[n] for n,h in pmu.items() if n!="probe/self.so"),"PMU source mismatch")
    pins[table] = digest(files[table])
    for name,h in pins.items():
        if name in OMIT:
            continue
        src = files[name]
        local = HERE/name
        check(digest(src)==h,f"Archive source mismatch: {name}")
        if local.is_file():
            check(digest(local)==h,f"Local source mismatch: {name}")
            src = local
        path = work/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(src.read_bytes())
        check(digest(path)==h,f"Staged source mismatch: {name}")
    print("Frozen inputs verified", len(pins)-len(OMIT),"PMU self.so metadata only",pmu["probe/self.so"],
          flush=True)
    return pins


def execute(work, script, *args):
    # An isolated interpreter sees only pinned inputs plus the explicitly
    # staged records. The command lines are all fixed replay modes below.
    bootstrap = ("import runpy,sys,os; sys.argv.pop(0); "
                 "sys.path[:0]=[os.path.dirname(os.path.abspath(sys.argv[0])),os.getcwd()]; "
                 "runpy.run_path(sys.argv[0],run_name='__main__')")
    subprocess.run([sys.executable,"-I","-B","-X","utf8","-c",bootstrap,script,*args],
                   cwd=work,check=True)


class Replay:
    def __init__(self, u, root, work, src, small, raw, pins):
        self.u,self.root,self.work,self.src = u,root,work,src
        self.small,self.raw,self.pins = small,raw,pins
        self.report = load(src["pack_report.json"])["runs"]
        self.times = load(src["refs/metric_times.json"])
        self.seen = set()
        self.previous = None
        self.model = None
        self.shapes = {}
        self.csv_count = 0
        self.rejected = 0
        self.profile_count = 0
        self.verifier = module(work/"verify.py",pins["verify.py"])
        self.reducer = (module(work/"confirm/paired_summary_sc.py",pins["confirm/paired_summary_sc.py"])
                        if "confirm/input.sha256" in pins else None)
        self.stage("health.csv")

    def stage(self, name, target=None):
        # Call only with a fixed name or one derived from a registered schedule.
        path = self.work/(target or name)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(self.src[name].read_bytes())
        check(digest(path)==self.small[name],f"Data changed during replay: {name}")
        return path

    def equal(self, *names):
        for name in names:
            check((self.work/name).read_bytes()==self.src[name].read_bytes(),f"Replay differs: {name}")
            self.csv_count += int(name.endswith(".csv"))

    def status(self, *names):
        for n in names:
            check(self.stage(n+".status").read_bytes().strip()==b"0", f"Failed stage: {n}")

    def boundary(self, n):
        stamps = []
        for ext in (".before",".after"):
            data = self.src[n+ext].read_text(encoding="utf8",errors="replace")
            check(data.count("No process in device")==2 and "DEVICE_BUSY" not in data and
                  all(re.search(fr"(?m)^\s*3\s+{i}\s+{i+6}\s+{i+6}\b",data) for i in (0,1)),
                  f"Device boundary changed: {n}{ext}")
            stamps.append(datetime.fromisoformat(data.splitlines()[0]))
        start,end = stamps
        check(start<=end and (self.previous is None or self.previous<=start),f"Overlapping run: {n}")
        self.previous = end
        sampled = self.verifier.device_summary(self.src[n+".devices"])
        check(sampled["sampling_complete"] and not sampled["external_pids_sampled"],("occupancy",n))

    def profile(self, prefix, rank, level):
        for kind in ("step_trace_time.csv",f"profiler_info_{rank}.json","trace_view.json","kernel_details.csv"):
            raw = kind in ("trace_view.json","kernel_details.csv")
            paths = [p for p in (self.raw if raw else self.src)
                     if p.startswith(prefix+"profile/") and p.endswith("/"+kind)]
            check(len(paths)==1,f"Missing or duplicate profile: {prefix}{kind}")
            if not raw:
                path = self.stage(paths[0],prefix+"profile/"+kind)
                if kind.endswith(".json"):
                    cfg = load(path)["config"]
                    plan = cfg["common_config"]["schedule"]
                    check(cfg["experimental_config"]["_profiler_level"]==level and
                          [plan[k] for k in ("wait","active","warmup","repeat","skip_first")]==[3,3,0,1,0],
                          f"Profile schedule: {prefix}")
        self.profile_count += 1

    def leg(self, n, k, mode):
        check(n not in self.seen,f"Reused run: {n}")
        self.seen.add(n)
        info = self.report[n]
        check(info["status"]=="0" and not info["missing"] and not info["excluded"] and
              info["mode"]==mode and info["variant"]=="sc"+k and
              n+"/exclude.json" not in self.src and n+".exclude" not in self.src,("invalid run",n))
        for suffix in (".exit",".log",".before",".after",".devices"):
            self.stage(n+suffix)
        check(self.src[n+".exit"].read_bytes().strip()==b"0",n)
        self.boundary(n)
        log = self.src[n+".log"].read_text(encoding="utf8",errors="replace")
        lines = log.splitlines()
        audit = int(mode in ("epoch_guard","audit"))
        actual = "audit" if mode=="epoch_guard" else mode
        for marker in (f"variant sc{k} 00000 mode {actual}", "EPOCH_CONF "+str(int(k=="t")),
                       "SCRATCH_CONF "+str(int(k in "stod")), "DEMAND 0", "EVENT_REUSE 0 PROGRESS 0",
                       f"CHECKPOINT_SIDE {int(k not in 'ao')} AUDIT {audit} INTEGRAL 0",
                       f"ADDR_CONF INPUT {int(k in 'bst')} AUDIT {audit}", "POLICY default default 0 6,7"):
            check([x for x in lines if x.startswith(marker.split()[0]+" ")]==[marker],(n,marker))
        for key in (f"variant-sc{k}.sh","overlay/checkpoint_scratch.py","overlay/sitecustomize.py",
                    "run.sh","launch.sh","workload/train.py","addr_pkg/torch_npu/lib/libtorch_npu.so",
                    "five/torch_npu/lib/libtorch_npu.so"):
            check(re.search("^"+self.pins[key]+r"  (?:/[^ \r\n]*/)?"+re.escape(key)+"$",log,re.M),
                  ("launch hash",n,key))
        if mode=="epoch_guard":
            for rank in (0,1):
                check(log.count(f"EPOCH_GUARD_OK rank={rank} arm={k}")==1,("guard",n,rank))
            return
        for i in (0,1):
            prefix = f"{n}/rank00{i}/"
            for file in ("metrics.json","runtime.json","deepspeed.json","moe_config.json"):
                self.stage(prefix+file)
            model = load(self.src[prefix+"moe_config.json"])
            if self.model is None:
                self.model = model
            runtime = load(self.src[prefix+"runtime.json"])
            metrics = load(self.src[prefix+"metrics.json"])
            weights = {Path(p).name:v for p,v in self.pins.items() if p.startswith("weights/")}
            check(model==self.model and runtime["checkpoint_sha256"]==weights and
                  runtime["model_config_sha256"]==self.pins["workload/configs/customer_proxy.json"] and
                  load(self.src[prefix+"deepspeed.json"])==load(self.work/"workload/configs/deepspeed_zero1_bf16.json")
                  and not metrics["skipped_steps"], ("model or update",n,i))
            key = (i,runtime["warmup_steps"],metrics["steps"])
            check(self.shapes.setdefault(key,metrics["step_shapes"])==metrics["step_shapes"],("input order",n,i))
            for file,expected in (("phases.json","phase"),("samples.npz","audit"),("pmu.json","inspect")):
                check((prefix+file in self.src)==(mode==expected),("diagnostics",prefix,file))
                if mode==expected:
                    self.stage(prefix+file)
            if mode in ("level2","profile"):
                self.profile(prefix,i,"Level2" if mode=="level2" else "Level0")

    def level2(self, runs, external_pin):
        st = runs==ST
        tag = "ST" if st else "BS"
        table,archive,log,summary = (("refs/traces.sha256","preview.tgz","sample.out","refs/screen_epoch.json")
            if st else ("bs_l2/inputs.sha256","bs_l2/preview.tgz","bs_l2/sample.out","bs_l2/summary.json"))
        for name in (table,log):
            self.stage(name)
        if external_pin:
            check(self.small[table]==external_pin.lower(),f"{tag} external manifest digest mismatch")
        for n in runs:
            self.leg(n,n[-1],"level2")
        if st:
            execute(self.work,"validate.py","level2")
        else:
            # The original BS launcher uses validate.leg on the c-prefixed run IDs.
            code = ("import sys,os; sys.path.insert(0,os.getcwd()); from validate import leg; "
                    "ref={}; [leg(n,'level2',ref) for n in ('cdb','cds','cd2s','cd2b')]")
            subprocess.run([sys.executable,"-I","-B","-X","utf8","-c",code],cwd=self.work,check=True)
        kinds = ("trace_view.json","kernel_details.csv","step_trace_time.csv")
        inputs = {k:h for k,h in (self.small|self.raw).items() if k.split("/")[0] in runs and
                  k.split("/")[-1] in kinds}
        required = {(n,f"rank00{i}",kind) for n in runs for i in (0,1) for kind in kinds}
        check(len(inputs)==24 and {(k.split("/")[0],k.split("/")[1],k.split("/")[-1]) for k in inputs}
              ==required and inputs==self.u.manifest(self.src[table].read_bytes(),table),
              f"{tag} Level2 inputs differ from final archive")
        for path in (self.root/table,HERE/table):
            if path.is_file():
                check(digest(path)==self.small[table],f"{tag} local preview manifest changed")
        lines = self.src[log].read_text(encoding="utf8",errors="replace").splitlines()
        [archive_pin] = [s[:64] for s in lines if re.fullmatch("[0-9a-f]{64}  "+re.escape(archive),s)]
        check(lines.count(self.small[table]+"  "+table)==1,f"{tag} manifest not in capture log")
        if (self.root/archive).is_file():
            check(digest(self.root/archive)==archive_pin,f"{tag} local preview changed")
        if summary not in self.src:
            print(tag,"24 named input digests match, no Level2 report")
            return False,False
        gate = load(self.stage(summary))
        host_copy = HERE/("l2" if st else "bs_l2")/"replay/summary.json"
        if host_copy.is_file():
            check(digest(host_copy)==self.small[summary],f"{tag} Level2 report differs from local copy")
        [source] = gate["sources"]
        check(not gate["self_test"] and gate["runs"]==list(runs) and gate["inputs"]==24 and
              source["manifest_sha256"]==self.small[table] and source["archive_sha256"]==archive_pin,
              f"{tag} Level2 binding")
        passed = gate["structural_pass"]
        check(passed==(gate["issue_count"]==0),f"{tag} inconsistent structural verdict")
        pairs = gate["pairs"]
        if passed:
            check(gate["frames"]==672 and len(pairs)==4 and {(p["order"],p["device"]) for p in pairs}
                  =={(o,d) for o in (tag,tag[::-1]) for d in (6,7)},f"{tag} incomplete coverage")
        shorter = passed and all(0<p["saved_union_ms"]<math.inf for p in pairs)
        check(gate["st_ts_kernel_union_shorter" if st else "bs_sb_kernel_union_shorter"]==shorter,
              f"{tag} inconsistent kernel-union decision")
        print(tag,"24 Level2 hashes match, registered structural pass",passed,"shorter union",shorter)
        return passed,shorter

    def intervals(self):
        """Replay interval_health.py at its original cutoff, before ST retries.

        Use host clock stamps, not extraction times or the verifier's local TZ.
        Only metrics already present at the end of short.sh can enter the CSV.
        """
        samples = defaultdict(list)
        with self.src["health.csv"].open(encoding="utf8",newline="") as f:
            for row in csv.DictReader(f):
                if row["run"] in self.seen and row.get("kernel_ticks"):
                    row["t"] = datetime.fromisoformat(row["local_time"]).timestamp()
                    samples[row["run"],row["worker"]].append(row)
        data = []
        def clock(t):
            return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).strftime("%H:%M:%S")
        for (name,rank),series in samples.items():
            file = f"{name}/rank00{rank}/metrics.json"
            if file not in self.src:
                continue
            duration = load(self.src[file])["synchronized_seconds"]
            end = self.times[file]
            start = end-duration
            rows = [x for x in series if start+5<=x["t"]<=end-5]
            if len(rows)<2:
                continue
            def delta(field):
                return int(rows[-1][field])-int(rows[0][field])
            data.append(dict(run=name,rank=rank,end_mtime=end,sec=round(duration,3),
                start_utc8=clock(start),end_utc8=clock(end),n=len(rows),start_sample=rows[0]["local_time"],
                end_sample=rows[-1]["local_time"],start_faults=rows[0]["major_faults"],
                faults=delta("major_faults"),read_MiB=round(delta("io_read")/1048576,3),
                D=sum(x["state"]=="D" for x in rows),user_ticks=delta("user_ticks"),sys_ticks=delta("kernel_ticks"),
                node6_free_MiB=min(int(x["node6_free_kb"]) for x in rows)//1024,
                node6_inactive_file_MiB=min(int(x["node6_inactive_file_kb"]) for x in rows)//1024))
        check(data,"Missing initial health intervals")
        with (self.work/"interval_health.csv").open("x",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        self.equal("interval_health.csv")

    def short(self, st):
        folder,letters,arms,script = (("rescreen","stu","st","clean.py") if st else
                                      ("confirm","xyz","bs","short.py"))
        for file in ("times.json","attempts.csv","windows.csv","selected.csv"):
            self.stage(folder+"/"+file)
        with (self.work/folder/"attempts.csv").open(encoding="utf8",newline="") as f:
            attempts = list(csv.DictReader(f))
        # Both original orders first, then the first order's retries, then
        # the second's. Reproduce the decision to stop at the first clean pair.
        plan = [(1,0),(2,0)]
        for i in (1,2):
            j = i-1
            while attempts[j]["accepted"]=="0":
                trial = int(attempts[j]["trial"])+1
                check(trial<=2,"Short pair retry budget exceeded")
                j = len(plan)
                plan.append((i,trial))
        check(len(plan)==len(attempts),"Unexpected short trials")
        anchors = {}
        for j,((i,trial),row) in enumerate(zip(plan,attempts)):
            prefix = letters[trial]+str(i)
            order = arms if i==1 else arms[::-1]
            check(row["prefix"]==prefix and row["order"]==order.upper() and int(row["trial"])==trial,
                  ("short order",prefix))
            for k in order:
                n = prefix+k
                self.leg(n,k,"short")
                for rank in (0,1):
                    anchors[f"{n}-{rank}"] = self.times[f"{n}/rank00{rank}/metrics.json"]
            if st and j==1:
                execute(self.work,"validate.py","short")
                self.equal("short_epoch.csv")
                self.intervals()
        check(load(self.work/folder/"times.json")==anchors,f"{folder} timing anchor mismatch")
        execute(self.work,folder+"/"+script,"--check")
        self.csv_count += 3
        with (self.work/folder/"selected.csv").open(encoding="utf8",newline="") as f:
            selected = list(csv.DictReader(f))
        check(len(selected)==2 and all(x["accepted"]=="1" for x in selected),folder)
        return all(float(x["gain_pct"])>.2 for x in selected)

    def exclusion(self, rec, mode, baseline):
        self.rejected += 1
        for name,arm in zip(rec["names"],rec["order"]):
            check(name not in self.seen,("repeated rejected run",name))
            self.excluded.add(name)
            if name not in self.report:
                remains = {n for n in self.src if n.startswith((name+"/",name+"."))}
                if remains=={name+".wait"}:
                    check(rec["reason"]=="not admitted" and
                          b"Still busy, no training started." in self.src[name+".wait"].read_bytes(),name)
                else:
                    check(not remains,("orphaned run",name))
                continue
            self.seen.add(name)
            info = self.report[name]
            marker = name+"/exclude.json"
            check(info["excluded"] and self.src[name+".exit"].read_text().strip()==info["status"],name)
            if marker in self.src:
                check(canonical(self.stage(marker))==rec,("exclusion marker",name))
            if info["status"]=="0":
                check(marker in self.src and info["mode"]==mode and info["variant"]=="sc"+arm,name)
        if "end_mtime" in rec:
            values = []
            for n,k in zip(rec["names"],rec["order"]):
                seconds = [load(self.stage(f"{n}/rank00{i}/metrics.json"))["synchronized_seconds"]
                           for i in (0,1)]
                values.append(dict(arm=k,ms=max(seconds)*1000/50))
            drift = self.reducer.assess(rec["block"],mode,values,baseline)
            _,_,issue = self.reducer.host_health(self.work,rec["names"],rec["end_mtime"])
            check(rec.get("health_failure")==issue and rec["reason"]==" | ".join(x for x in (drift,issue) if x),
                  ("unreproduced exclusion",rec["block"]))
        else:
            print("Retained failure without a complete timing window",rec["names"],rec["reason"])

    def trials(self, state, group, verdict, diagnostic=False):
        r = self.reducer
        arms = r.GROUPS[group]
        spec = {}
        for key,(mode,order) in r.plan(arms).items():
            if not diagnostic or mode=="profile":
                spec[key] = (mode,order)
            if key==("profile2" if diagnostic else TERMINAL[verdict]):
                break
        check(list(state["blocks"])==list(spec),("nonterminal or extra blocks",group))
        pending = iter(state["attempts"])
        baseline = {}
        for key,(mode,order) in spec.items():
            block = state["blocks"][key]
            check(1<=block["trial"]<=3,("retry budget",key))
            for i in range(1,block["trial"]+1):
                rec = next(pending,None)
                names = r.leg_names(group,key,i,order)
                if diagnostic:
                    names = ["diag_"+n for n in names]
                final = i==block["trial"]
                check(rec and rec["block"]==key and rec["trial"]==i and rec["order"]==order
                      and rec["names"]==names and ((final and rec==block and rec["status"]=="accepted")
                      or (not final and rec["status"]=="excluded" and rec.get("reason"))),
                      ("unexpected trial",group,key,i))
                if "end_mtime" in rec or (final and mode!="profile"):
                    expected = {n:[self.times[f"{n}/rank00{rank}/metrics.json"] for rank in (0,1)] for n in names}
                    check(rec.get("end_mtime")==expected,("host timing anchors",names))
                if not final:
                    self.exclusion(rec,mode,baseline)
                    continue
                for n,k in zip(names,order):
                    self.leg(n,k,mode)
                    if "_" in key:
                        seconds = [load(self.src[f"{n}/rank00{rank}/metrics.json"])["synchronized_seconds"]
                                   for rank in (0,1)]
                        baseline.setdefault((mode,k),[]).append(dict(arm=k,ms=max(seconds)*1000/50))
        check(next(pending,None) is None,("unaccounted attempts",group))

    def formal(self, group):
        r = self.reducer
        state = canonical(self.stage(r.manifest_name(group)))
        check(state["group"]==group and state["arms"]==r.GROUPS[group],group)
        prefix = f"paired_{group}_"
        found = {p for p in self.src if "/" not in p and p.startswith(prefix) and p.endswith(".csv")}
        allowed = ("legs","steps","phase","levels","pairs","summary","attribution",
                   "eight","control_batch","phase_pairs","health","excluded")
        check(found <= {prefix+tag+".csv" for tag in allowed},("unrecognized tables",group))
        for name in sorted(found):
            self.stage(name)
        with (self.work/(prefix+"summary.csv")).open(encoding="utf8",newline="") as f:
            row, = csv.DictReader(f)
        verdict = row["verdict"]
        check(verdict in TERMINAL,("incomplete group",group))
        self.trials(state,group,verdict)
        execute(self.work,"confirm/paired_summary_sc.py",group,"--check-only")
        self.csv_count += len(found)
        base = f"diag_{group}_level0"
        found = {p for p in self.src if "/" not in p and p.startswith(base) and p.endswith((".json",".csv"))}
        if verdict=="input_confounded":
            check(found=={base+suffix for suffix in (".json","_steps.csv","_levels.csv")},
                  ("incomplete diagnostic",group))
            for name in sorted(found):
                self.stage(name)
            state = canonical(self.work/(base+".json"))
            self.trials(state,group,verdict,True)
            execute(self.work,"confirm/diag_level0_sc.py","--group",group,"--check-only")
            self.csv_count += 2
        else:
            check(not found,("unexpected diagnostic",group))
        return verdict

    def groups(self, eligible):
        results = {}
        for group in ("bs","direct","solo","ds"):
            state = f"paired_{group}.json"
            audit = f"audit_{group}.json"
            results[group] = UNMEASURED
            if group!="bs" and audit in self.src:
                r = self.reducer
                check(r and all(results[g]==PASS for g in r.PRIOR[group]),("ineligible audit",group))
                k = "a" if group=="direct" else r.GROUPS[group][1]
                if group!="direct":
                    self.stage(f"confirm/{group}_trigger.json")
                    r.check_trigger(self.work,group)
                for i in (1,2):
                    self.leg(f"v{k}{i}",k,"audit")
                execute(self.work,"confirm/audit_direct.py",group)
                self.equal(audit)
            if state in self.src:
                check(eligible and self.reducer and (group=="bs" or audit in self.src),
                      ("missing screening or audit",group))
                results[group] = self.formal(group)
            else:
                check(not any(p.startswith((f"paired_{group}_",f"diag_{group}_level0")) and
                              p.endswith((".json",".csv")) for p in self.src),("orphaned group",group))
        return results

    def all(self, st_pin, bs_pin):
        self.excluded = set()
        self.status("setup","guard","audit","sample","pmu","series","start")
        for k in "bst":
            self.leg("g"+k,k,"epoch_guard")
        for n in AUDIT:
            self.leg(n,n[1],"audit")
        execute(self.work,"validate.py","audit")
        self.equal("audit_scratch.json","numeric.csv","hits.csv")
        if self.reducer:
            self.reducer.validate_audit(load(self.work/"audit_scratch.json"),"bs")
        st_valid,st_kernel = self.level2(ST,st_pin)
        for n in PMU:
            self.leg(n,n[-1],"inspect")
        execute(self.work,"cpu.py")
        self.equal("scpmu/cpu_detail.csv","scpmu/cpu_pairs.csv")
        screen = {"ST_short":UNMEASURED,"ST_kernel":st_kernel,
                  "BS_short":UNMEASURED,"BS_kernel":UNMEASURED}
        if "rescreen/attempts.csv" in self.src or "s1s" in self.report:
            check(st_valid,"ST short after failed structural check")
            self.status("short","test_short")
            screen["ST_short"] = self.short(True)
        if "bs_l2/inputs.sha256" in self.src or "cdb" in self.report:
            check(screen["ST_short"]!=UNMEASURED,"Missing ST screen before BS")
            self.status("sample_bs")
            valid,shorter = self.level2(BS,bs_pin)
            screen["BS_kernel"] = shorter
            if "confirm/attempts.csv" in self.src or "x1b" in self.report:
                check(valid and shorter,"BS short after failed Level2 condition")
                self.status("short_bs")
                screen["BS_short"] = self.short(False)
        else:
            check(not bs_pin and "bs_l2/summary.json" not in self.src,"Missing requested BS Level2 inputs")
        verdicts = self.groups(screen["BS_short"] is True and screen["BS_kernel"] is True)
        report = load(self.src["pack_report.json"])
        exits = {n[:-5] for n in self.src if "/" not in n and n.endswith(".exit")}
        check(self.seen==exits==set(self.report),("unexplained runs",sorted((exits^self.seen)|(exits^set(self.report)))))
        check(sorted(self.excluded)==report["excluded_by_manifest"] and not report["omitted"],"Exclusion inventory")
        check(set(self.times)=={n for n in self.src if re.fullmatch(r"[\w.-]+/rank00[01]/metrics.json",n)}
              and all(0<v<math.inf for v in self.times.values()),"Metric time inventory")
        print("EPOCH_REPLAY_OK",json.dumps(dict(screening=screen,formal=verdicts,runs=len(self.seen),
              excluded_pairs=self.rejected,profiles_by_rank=self.profile_count,matched_csv=self.csv_count),
              sort_keys=True))
        print("Consistency only. Recompute Level2 timelines separately. A screen pass requires human review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE,help="Archive directory, default epoch root")
    parser.add_argument("--archives-sha256",required=True,help="External digest of archives.sha256")
    parser.add_argument("--manifest-sha256",help="External digest of refs/traces.sha256")
    parser.add_argument("--bs-manifest-sha256",help="External digest of bs_l2/inputs.sha256")
    args = parser.parse_args()
    check(__debug__ and re.fullmatch("[0-9a-fA-F]{64}",args.archives_sha256),
          "Supply a valid outer digest and run without -O")
    u = module(HERE/"unpack_verified.py",UNPACK)
    root = u.absolute(args.root)
    with tempfile.TemporaryDirectory(prefix="epoch-check-") as tmp:
        src,small,raw = evidence(u,root,Path(tmp),args.archives_sha256.lower())
        work = Path(tmp)/"replay"
        work.mkdir()
        pins = sources(u,src,work)
        runner = Replay(u,root,work,src,small,raw,pins)
        runner.all(args.manifest_sha256,args.bs_manifest_sha256)


if __name__=="__main__":
    main()
