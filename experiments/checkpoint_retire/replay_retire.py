"""Replay the Qwen3 checkpoint RETIRE experiment offline. Python 3.11+ and NumPy.

    python -I -B -X utf8 replay_retire.py --sources-only
    python -I -B -X utf8 replay_retire.py --archives-sha256 HEX [--manifest-sha256 HEX]

Use an independently supplied SHA-256 of archives.sha256, and optionally of
refs/traces.sha256. With evidence/ present, verify it against the archives.
Otherwise unpack only the lightweight results into a disposable directory.
No training, shell, live rescreen or profiler analysis code runs. Level2 input
digests and the archived screening decision are checked here. Recompute the
timelines separately under l2/. No timing here is a formal throughput claim.
"""
import argparse
from collections import defaultdict
from contextlib import chdir, redirect_stdout
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType

HERE = Path(__file__).resolve().parent
UNPACK = "d15f2c3e1f9bc19d47ea335f2f7b55f40610579be8bdaf06aa2e936b67a8c18d"
REGISTERED = {
    "local.sha256": "bc4246a3767b01a8b4f38b296dbfa39e18336894f59d12fd2a38dbafedcd1751",
    "scratch.sha256": "2ef4e2d50c34b427d8739c8dc6c93dbe422a3127a0f58629ec9fe7d99f94f1cd",
    "protocol.sha256": "7e666b6dab15f05e12b42e458ff86eda3c0930f58b2349c2ce5081bc0abf30e4",
}
HOST = {
    "frozen.sha256": "9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420",
    "rescreen/input.sha256": "110d644dcd10a6a9a46480b0d03df36c2aa071c20e8fd7c9f479e17707ffd293",
}
LIB = "addr_pkg/torch_npu/lib/libtorch_npu.so"
OMIT = {"weights/config.json", "weights/model.safetensors", "five/torch_npu/lib/libtorch_npu.so", LIB}
PMU = ("m1s", "m1u", "m2u", "m2s")
AUDIT = ("vb", "vs1", "vu", "vs2")
LEVEL2 = ("ds", "du", "d2u", "d2s")
COLS = "wall mono cpu core voluntary involuntary size enabled running cycles inst front back l1i l1d end".split()
EVENTS = ("cpu_cycles event=0x0011", "inst_retired event=0x0008", "stall_frontend event=0x0023",
          "stall_backend event=0x0024", "l1i_cache_refill event=0x0001", "l1d_cache_refill event=0x0003")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, pin):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == pin, f"SHA-256 mismatch: {path}")
    return data


def module(name, path, pin):
    # Only fixed offline helpers. Verify exactly the bytes compiled, without
    # adding the evidence directory to the Python import path.
    data = checked(path, pin)
    obj = ModuleType(name)
    obj.__file__ = str(path)
    sys.modules[name] = obj
    exec(compile(data, str(path), "exec"), obj.__dict__)
    return obj


def load(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def merge(pins, u, path, name):
    entries = u.manifest(checked(path, pins[name]), name)
    for key, value in entries.items():
        check(pins.setdefault(key, value) == value, f"Conflicting SHA-256: {key}")
    return entries


def local_sources(u):
    pins = {**REGISTERED, **HOST}
    for name in REGISTERED:
        declared = merge(pins, u, HERE/name, name)
        for file, pin in declared.items():
            path = HERE/file
            if name == "local.sha256" or path.is_file():
                check(digest(path) == pin, f"Local source changed: {file}")
    print("LOCAL_OK local.sha256, scratch.sha256, protocol.sha256 and registered local copies")
    return pins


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
    inventory = {"results.sha256", u.REPORT}
    tables = []
    for table in ("results.sha256","traces.sha256"):
        raw = reader.tables[table]
        check(raw==(ev/table).read_bytes(), f"Extracted {table} changed")
        entries = u.manifest(raw,table)
        tables.append(entries)
        for name,h in entries.items():
            mapped = report["path_map"].get(name,name)
            file = ev/mapped
            if table=="results.sha256" or extracted or file.exists():
                check(digest(file)==h, f"Changed extracted file: {name}")
                inventory.add(mapped)
            if table=="results.sha256":
                paths[name] = file
    if existing:
        actual = {p.relative_to(ev).as_posix() for p in ev.rglob("*") if p.is_file()}
        check(actual==inventory, ("Unexpected evidence inventory",sorted(actual^inventory)))
    return paths,tables[0],tables[1]


def sources(u, pins, files, work):
    setup = files["setup.out"].read_text(encoding="utf8").splitlines()
    for name in ("scratch.sha256","protocol.sha256",*HOST):
        check(f"{pins[name]}  {name}" in setup, f"Missing registration from setup: {name}")
    for name in (*REGISTERED, *HOST):
        merge(pins, u, files[name], name)
    # Only the PMU library was compiled on the measurement host. Its binary
    # is not in the download. Never attempt to load that library here.
    pmu = "probe/pmu.sha256"
    data = u.manifest(files[pmu].read_bytes(), pmu)
    check(set(data) == {"plan.md", "pmu.sh", "cpu.py", "probe/self.c", "probe/self.so",
                        "probe/measure.py", "probe/sitecustomize.py"}
          and all(h == pins[f] for f,h in data.items() if f != "probe/self.so"), "PMU source mismatch")
    pins[pmu] = digest(files[pmu])
    for name, pin in pins.items():
        if name in OMIT:
            continue
        payload = checked(files[name], pin)
        if (HERE/name).is_file():
            checked(HERE/name, pin)
        target = work/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
    log = files["refs/final_check.log"].read_text(encoding="utf8", errors="replace").splitlines()
    check(all(f"{name}: OK" in log for name in set(pins).difference(REGISTERED, HOST, {pmu})),
          "Missing final host verification")
    check("probe/self.so: OK" in log, "Missing host PMU check")
    print("HOST_OK", len(pins)-len(OMIT), "pinned files. PMU self.so hash (host only)", data["probe/self.so"])


def boundary(path):
    lines = path.read_text(encoding="utf8", errors="replace").splitlines()
    check(sum("No process in device" in x for x in lines)==2 and not any("DEVICE_BUSY" in x for x in lines)
          and all(["3",str(i),str(i+6),str(i+6),"Ascend910"] in [x.split() for x in lines] for i in (0,1)),
          f"Device mapping or availability changed: {path}")
    return datetime.fromisoformat(lines[0]).timestamp()


class Replay:
    def __init__(self, u, root, work, src, small, raw, pins):
        self.u,self.root,self.work,self.src = u,root,work,src
        self.small,self.raw,self.pins = small,raw,pins
        report = load(src["pack_report.json"])
        check(not report["omitted"] and not report["retained_failures"], "Unexpected omissions or failed attempts")
        self.report = report["runs"]
        self.times = load(src["refs/metric_times.json"])
        self.seen = set()
        self.previous = 0
        self.model = None
        self.shapes = {}
        self.pids = {}
        self.csv_count = 0
        self.profile_count = 0
        self.stage("health.csv")
        self.health = defaultdict(list)
        for row in table(self.work/"health.csv"):
            if row.get("kernel_ticks"):
                row["t"] = datetime.fromisoformat(row["local_time"]).timestamp()
                self.health[row["run"],row["worker"]].append(row)
        self.verifier = module("verify",work/"verify.py",pins["verify.py"])
        self.compare = module("compare",work/"compare.py",pins["compare.py"])
        module("common",work/"validation/common.py",pins["validation/common.py"])
        module("audit",work/"validation/audit.py",pins["validation/audit.py"])
        self.validate = module("validate",work/"validate.py",pins["validate.py"])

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
            if (self.root/name).is_file():
                check(digest(self.root/name)==self.small[name],f"Local report differs: {name}")
            self.csv_count += int(name.endswith(".csv"))

    def status(self, *names):
        for n in names:
            check(self.stage(n+".status").read_bytes().strip()==b"0", f"Failed stage: {n}")
            if (self.root/(n+".status")).is_file():
                check(digest(self.root/(n+".status"))==self.small[n+".status"],f"Local status differs: {n}")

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
        start, end = (boundary(self.src[n+suffix]) for suffix in (".before",".after"))
        check(self.previous<=start<end, f"Overlapping run: {n}")
        self.previous = end
        sampled = self.verifier.device_summary(self.src[n+".devices"])
        check(sampled["sampling_complete"] and not sampled["external_pids_sampled"], ("occupancy",n))
        self.pids[n] = set(sampled["device_pids_sampled"])
        log = self.src[n+".log"].read_text(encoding="utf8",errors="replace")
        lines = log.splitlines()
        audit = int(mode in ("retire_guard","audit"))
        actual = "audit" if mode=="retire_guard" else mode
        for marker in (f"variant sc{k} 00000 mode {actual}", "EPOCH_CONF 0", "RETIRE_CONF "+str(int(k=="u")),
                       "SCRATCH_CONF "+str(int(k in "su")), "DEMAND 0", "EVENT_REUSE 0 PROGRESS 0",
                       f"CHECKPOINT_SIDE 1 AUDIT {audit} INTEGRAL 0",
                       f"ADDR_CONF INPUT 1 AUDIT {audit}", "POLICY default default 0 6,7"):
            check([x for x in lines if x.startswith(marker.split()[0]+" ")]==[marker],(n,marker))
        for key in (f"variant-sc{k}.sh","overlay/checkpoint_scratch.py","overlay/sitecustomize.py",
                    "run.sh","launch.sh","workload/train.py","addr_pkg/torch_npu/lib/libtorch_npu.so",
                    "five/torch_npu/lib/libtorch_npu.so"):
            check(re.search("^"+self.pins[key]+r"  (?:/[^ \r\n]*/)?"+re.escape(key)+"$",log,re.M),
                  ("launch hash",n,key))
        if mode=="retire_guard":
            for rank in (0,1):
                check(log.count(f"RETIRE_GUARD_OK rank={rank} arm={k}")==1,("guard",n,rank))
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
            check(runtime["torch"]=="2.10.0+cpu" and runtime["deepspeed"]=="0.19.3" and
                  runtime["torch_npu"]=="2.10.0.post6+git38e483e.hstu5.default1" and
                  runtime["libtorch_npu"]=={"/job/q67retire-ldCZkG/"+LIB:self.pins[LIB]},
                  ("runtime",n,i))
            mtime = self.times[prefix+"metrics.json"]
            check(start <= mtime-metrics["synchronized_seconds"] < mtime < end+1,
                  ("metrics timestamp",n,i))
            key = (i,runtime["warmup_steps"],metrics["steps"])
            check(self.shapes.setdefault(key,metrics["step_shapes"])==metrics["step_shapes"],("input order",n,i))
            for file,expected in (("phases.json","phase"),("samples.npz","audit"),("pmu.json","inspect")):
                check((prefix+file in self.src)==(mode==expected),("diagnostics",prefix,file))
                if mode==expected:
                    self.stage(prefix+file)
            if mode=="level2":
                self.profile(prefix,i,"Level2")

    def audit(self):
        for k in "bsu":
            self.leg("g"+k,k,"retire_guard")
        for n in AUDIT:
            self.leg(n,n[1],"audit")
        # validate.audit imports audit from validation/. Both it and common
        # are already registered above from hash-checked memory.
        original = sys.path[:]
        try:
            with redirect_stdout(io.StringIO()):
                self.validate.audit()
        finally:
            sys.path[:] = original
        self.equal("audit_scratch.json","numeric.csv","hits.csv")
        result = load(self.work/"audit_scratch.json")
        nums = table(self.work/"numeric.csv")
        hits = result["hits"]
        check(len(nums)==12 and set(hits)==set(AUDIT), "Audit count")
        for rank in (0,1):
            check(hits["vb"][rank]["integer_visits"]==0, "Disabled control visited dispatch")
            visits = [hits[k][rank]["integer_visits"] for k in ("vs1","vu","vs2")]
            print("AUDIT_OK device",rank+6,"S/U/S visits",visits,
                  "retired",hits["vu"][rank]["integer_retired"])
        print("Audit maxima", {key:max(float(x[key]) for x in nums)
              for key in ("loss_max_abs","logits","grad","updated","dense","lookup")},
              "hash differences", [(x["pair"],x["device"],x["hash_diff"]) for x in nums if x["hash_diff"]])

    def level2(self, external_pin):
        for n in LEVEL2:
            self.leg(n,n[-1],"level2")
        self.validate.check_group("level2")
        name = "refs/traces.sha256"
        if external_pin:
            check(self.small[name]==external_pin.lower(), "External Level2 manifest mismatch")
        kinds = ("trace_view.json","kernel_details.csv","step_trace_time.csv")
        inputs = {p:h for p,h in (self.small|self.raw).items() if p.split("/")[0] in LEVEL2 and
                  p.split("/")[-1] in kinds}
        manifest = self.u.manifest(self.src[name].read_bytes(),name)
        check(len(inputs)==24 and inputs==manifest, "Level2 input manifest differs from archives")
        check(self.src["refs/files.log"].read_text(encoding="utf8").splitlines()==list(manifest),
              "Level2 input inventory")
        log = self.src["sample.out"].read_text(encoding="utf8",errors="replace").splitlines()
        [archive_pin] = [s[:64] for s in log if re.fullmatch(r"[0-9a-f]{64}  preview\.tgz",s)]
        check(log.count(self.small[name]+"  "+name)==1, "Level2 digest missing from host log")
        for local,pin in ((name,self.small[name]),("preview.tgz",archive_pin)):
            if (self.root/local).is_file():
                check(digest(self.root/local)==pin, f"Changed local Level2 input {local}")
        summary = "refs/screen_retire.json"
        if summary not in self.src:
            print("LEVEL2_INPUTS_OK no structural summary archived")
            return None,None
        gate = load(self.src[summary])
        [source] = gate["sources"]
        check(not gate["self_test"] and gate["runs"]==list(LEVEL2) and gate["inputs"]==24 and
              source["manifest_sha256"]==self.small[name] and source["archive_sha256"]==archive_pin,
              "Level2 summary bound to other inputs")
        passed = gate["structural_pass"]
        check(passed is (gate["issue_count"]==0), "Inconsistent structural gate")
        pairs = gate["pairs"]
        if passed:
            check(gate["frames"]==672 and len(pairs)==4 and {(p["order"],p["device"]) for p in pairs}
                  =={(o,d) for o in ("SU","US") for d in (6,7)}, "Level2 coverage")
        shorter = passed and all(0<p["saved_union_ms"]<math.inf for p in pairs)
        check(gate["su_us_kernel_union_shorter"]==shorter, "Inconsistent union timing flag")
        print("LEVEL2_INPUTS_OK 24 digests, archived structural pass",passed,"shorter union",shorter)
        return passed,shorter

    def pmu(self):
        check(tuple(self.src["refs/events.log"].read_text().splitlines())==EVENTS, "Unexpected PMU events")
        for n in PMU:
            self.leg(n,n[-1],"inspect")
            for i in (0,1):
                data = load(self.work/n/f"rank00{i}/pmu.json")
                check(data["columns"]==COLS and data["tid"]>0, ("PMU columns or TID",n,i))
                previous = None
                for step in data["steps"]:
                    check(list(step)==["251","258","263"],("PMU anchors",n,i))
                    for values in step.values():
                        check(len(values)==16 and values[6]==6 and values[8]<=values[7]
                              and all(type(v) is int and v>=0 for v in values), ("PMU group",n,i))
                        if previous:
                            check(values[1]>previous[1] and all(values[j]>=previous[j]
                                  for j in (2,4,5,7,8,9,10,11,12,13,14)), ("PMU counter order",n,i))
                        previous = values
        # cpu.py writes two tables at module scope. Its only argument would
        # be the output directory, so clear all replay arguments first.
        args = sys.argv
        try:
            sys.argv = ["cpu.py"]
            with redirect_stdout(io.StringIO()):
                module("retire_cpu",self.work/"cpu.py",self.pins["cpu.py"])
        finally:
            sys.argv = args
        self.equal("scpmu/cpu_detail.csv","scpmu/cpu_pairs.csv")
        raw = table(self.work/"scpmu/cpu_detail.csv")
        pairs = table(self.work/"scpmu/cpu_pairs.csv")
        fwd = [r for r in pairs if r["span"]=="forward"]
        check(len(raw)==72 and len(pairs)==12 and len(fwd)==4, "PMU observation count")
        saved = [float(row["inst_saving_pct"]) for row in fwd]
        print("PMU_OK running min",min(float(r["running"]) for r in raw),"forward instruction saving %",saved)
        return all(x>0 for x in saved)

    def intervals(self):
        """Replay interval_health.py at its original cutoff, before SU retries.

        Use host clock stamps, not extraction times or the verifier's local TZ.
        Only metrics already present at the end of short.sh can enter the CSV.
        """
        data = []
        def clock(t):
            return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).strftime("%H:%M:%S")
        for (name,rank),series in self.health.items():
            if name not in self.seen:
                continue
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

    def measure(self,n,refs,anchors,windows):
        self.leg(n,n[-1],"short")
        data,_ = self.validate.leg(n,"short",refs)
        for rank,duration in enumerate(data["rank_seconds"]):
            end = self.times[f"{n}/rank00{rank}/metrics.json"]
            anchors[f"{n}-{rank}"] = end
            rows = [row for row in self.health[n,str(rank)] if end-duration+5<=row["t"]<=end-5]
            item = dict(run=n,device=rank+6,seconds=duration,end=end,n=len(rows),first="",last="",
                        faults="",read_bytes="",D="",min_free_node6_mib="",excluded_rank=1)
            if len(rows)>=4:
                ids = {r["pid"] for r in rows}
                check(len(ids)==1 and ids<=self.pids[n], ("rescreen worker",n,rank))
                for key in ("major_faults","io_read"):
                    check(all(int(b[key])>=int(a[key]) for a,b in zip(rows,rows[1:])),(n,rank,key))
                faults,read = (int(rows[-1][k])-int(rows[0][k]) for k in ("major_faults","io_read"))
                item.update(first=rows[0]["local_time"],last=rows[-1]["local_time"],faults=faults,
                    read_bytes=read,D=sum(r["state"]=="D" for r in rows),
                    min_free_node6_mib=min(int(r["node6_free_kb"]) for r in rows)//1024,
                    excluded_rank=int(faults>=50 and read>=1048576))
            windows.append(item)
        return 100*max(data["rank_seconds"])

    def short(self):
        # Independently reconstruct the live script's selection from raw health
        # samples. The live launcher and rescreen/clean.py are never executed.
        refs,anchors = {},{}
        windows,attempts,selected = [],[],[]
        def pair(i,trial):
            prefix = "stu"[trial]+str(i)
            order = "su" if i==1 else "us"
            times = {arm:self.measure(prefix+arm,refs,anchors,windows) for arm in order}
            clean = not any(r["excluded_rank"] for r in windows[-4:])
            s,u = times["s"],times["u"]
            entry = dict(order=order.upper(),prefix=prefix,trial=trial,accepted=int(clean),s_ms=s,u_ms=u,
                         s_sps=2048000/s,u_sps=2048000/u,gain_pct=100*(s/u-1),saved_ms=s-u)
            attempts.append(entry)
            return entry
        first = {i:pair(i,0) for i in (1,2)}
        self.validate.check_group("short")
        self.equal("short_retire.csv")
        self.intervals()
        for i in (1,2):
            row = first[i]
            for trial in (1,2):
                if row["accepted"]:
                    break
                row = pair(i,trial)
            if row["accepted"]:
                selected.append(row)
        check(load(self.src["rescreen/times.json"])==anchors,"Rescreen metric timestamps")
        tables = {"windows.csv":windows, "attempts.csv":attempts}
        if len(selected)==2:
            self.status("test_short")
            tables["selected.csv"] = selected
        else:
            check(self.src["test_short.status"].read_bytes().strip()==b"1" and
                  b"no complete healthy pairs" in self.src["test_short.out"].read_bytes(),
                  "Unexplained incomplete rescreen")
        check({"rescreen/"+f for f in tables}=={f for f in self.src if f.startswith("rescreen/")
              and f.endswith(".csv")}, "Unexpected rescreen tables")
        for filename,rows in tables.items():
            path = "rescreen/"+filename
            self.compare.write_csv(self.work/path,rows)
            self.equal(path)
        print("SHORT_OK",len(attempts),"attempts, first clean per order",
              [(r["order"],r["prefix"],r["gain_pct"]) for r in selected])
        return len(selected)==2 and all(r["gain_pct"]>.2 for r in selected)

    def run(self, manifest):
        self.status("setup","guard","audit","sample","pmu","series")
        self.audit()
        passed,shorter = self.level2(manifest)
        fewer = self.pmu()
        timing = None
        if "s1s" in self.report or any(name in self.src for name in
                ("short.status","test_short.status","short_retire.csv","rescreen/attempts.csv")):
            check(passed is True,"Short runs without verified structural pass")
            self.status("short")
            timing = self.short()
        else:
            check(not any(f.startswith("rescreen/") and f.endswith((".csv",".json")) for f in self.src),
                  "Orphaned rescreen output")
        check(boundary(self.src["refs/final_check.log"])>=self.previous, "Final device check out of order")
        exits = {n[:-5] for n in self.src if "/" not in n and n.endswith(".exit")}
        check(self.seen==exits==set(self.report),("Unexplained runs",sorted(exits^self.seen)))
        check(set(self.times)=={f"{n}/rank00{i}/metrics.json" for n in self.seen
              if self.report[n]["mode"]!="retire_guard" for i in (0,1)}, "Metric timestamp inventory")
        print("RETIRE_REPLAY_OK",json.dumps(dict(runs=len(self.seen),matched_csv=self.csv_count,
              profiles_by_rank=self.profile_count,structural_pass=passed,kernel_union_shorter=shorter,
              forward_instructions_lower=fewer,short_timing_pass=timing),sort_keys=True))
        print("Offline verification only. Level2 timeline analysis and formal acceptance are separate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archives-sha256",help="External SHA-256 of archives.sha256")
    group.add_argument("--sources-only",action="store_true",help="Only verify local source registrations")
    parser.add_argument("--manifest-sha256",help="Optional external SHA-256 of refs/traces.sha256")
    parser.add_argument("--root",type=Path,default=HERE,help="Directory containing the two archives")
    args = parser.parse_args()
    check(__debug__ and sys.flags.isolated and sys.dont_write_bytecode and sys.version_info>=(3,11),
          "Use Python 3.11+ with -I -B and without -O")
    for pin in (args.archives_sha256,args.manifest_sha256):
        check(pin is None or re.fullmatch("[0-9a-fA-F]{64}",pin),"Supply valid SHA-256 digests")
    path = HERE/"unpack_verified.py"
    if args.sources_only and not path.is_file():
        path = HERE.parent/"Qwen3-MoE-Infra67-epoch"/"unpack_verified.py"
    u = module("unpack_verified",path,UNPACK)
    pins = local_sources(u)
    if args.sources_only:
        check(args.manifest_sha256 is None, "Cannot verify Level2 inputs without archives")
        return
    root = u.absolute(args.root)
    with tempfile.TemporaryDirectory(prefix="retire-check-") as tmp:
        src,small,raw = evidence(u,root,Path(tmp),args.archives_sha256.lower())
        work = Path(tmp)/"replay"
        work.mkdir()
        sources(u,pins,src,work)
        with chdir(work):
            Replay(u,root,work,src,small,raw,pins).run(args.manifest_sha256)


if __name__=="__main__":
    main()
