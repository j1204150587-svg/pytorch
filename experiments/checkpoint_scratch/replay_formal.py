"""Offline replay of the archived scratch rescreen, BS, diagnostics and optional direct.

Run after unpack_verified.py and replay_scratch.py. Use the same two external
digest arguments. Python 3.11+ and NumPy. This checks the selected inputs and
the originally registered Level2 report. Use l2/analyze.py to recompute the
device timelines themselves. No archive scripts are imported from evidence/.
"""
import argparse
import csv
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import re
import sys
import subprocess
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay_scratch import PINS, RUNS, absolute, digest, evidence_files, manifest, require

# Frozen copies, independently saved before the long runs completed. These
# constrain both the executable inputs and the choice of the screening pair.
TABLES = {
    "rescreen/input.sha256": "bdc9c1053981b94b59a657b1a0d5328b0790a5f8c0eda74475a12835026354f5",
    "formal/formal.sha256": "5b9415dde6944ae3c29d7dd6d834d486bbc99a3d3149cbfcdec67e37e1f92e21",
    "probe/pmu.sha256": "8f3301d34dc1674c34ba85157c94b72c16dc54828dfed3e8448534f8ab34be17",
    "scratch.sha256": "ffbdc0cd93ff4d9b3489c478d7afdfae11d8cbb82d9dd0794e8199e26819a41d",
    "protocol.sha256": "efaafeadf0f42fad0660d31a7bce50ef77832ddd20d45511b516c6f9a07a0e80",
    "frozen.sha256": "9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420",
}
SCREEN = {
    "refs/traces.sha256": "78e9222dbdc8091677402881069213dc45f871f331f67a93d52b16c41ac38fe6",
    "refs/screen_level2.json": "ac2c892acce65a934dc7c3d6eebddabb7fff5cb0a4e1d2653241ca6d0ffab0e5",
    "sample.out": "770da1506c7360e9f13a4285fb044616fbb883cf6e64582e975298cb2e5bb660",
    "audit_scratch.json": "cb17e5c997448dbfaf5f662c624d434a490f8585fd30f5f1be3fdca31b2c6c28",
    "short_scratch.csv": "a6f35e15750977ec02cc5673e3fc253fa1445284ebf98f054d12b60e321eacec",
    "rescreen/selected.csv": "d068f6104fc8515a9c7d70b7aa3f1e12220cce3e044a6b358d45768dd2463de7",
    "rescreen/windows.csv": "f102329e47cd19ad2d6c3b7a08033eb58014580c2af1f8887d36595e8d3830c6",
    "rescreen/attempts.csv": "9b0c1e623555cc5288610b2e2309c6296c9b8fa7b9d43f33ade2876ab8a3e508",
    "rescreen/times.json": "fcb4bda34c4d50bda2a8c564f72ac79235476a9d8d4211daec7af8120b0053ad",
}
SHORT = ("s1b", "s1s", "s2s", "s2b", "t1b", "t1s")
PASS = "screen_passed_review_correctness_and_traces"
END_BLOCK = {"timing_unconfirmed": "steady4", "input_confounded": "phase2",
             "free_limit_failed": "profile2", PASS: "profile2"}
FORMAL_CSV = ("legs", "steps", "phase", "levels", "pairs", "summary",
              "attribution", "eight", "control_batch", "health", "excluded")
# No ELF, probe binary or model parameters are stored in the lightweight pack.
SKIP = {"weights/config.json", "weights/model.safetensors", "five/torch_npu/lib/libtorch_npu.so",
        "addr_pkg/torch_npu/lib/libtorch_npu.so", "probe/self.so"}


def registration():
    """Only load the local, checksum-verified reducer. It has no launch logic."""
    refs = {}
    for name, pin in (TABLES | SCREEN).items():
        if name == "frozen.sha256":
            continue  # Available in the archive; independently pinned above.
        require(digest(HERE/name) == pin, f"Local reference changed: {name}")
        if name in TABLES:
            refs.update(manifest((HERE/name).read_bytes(), name))
    name = "rescreen/paired_summary_sc.py"
    require(digest(HERE/name) == refs[name], "Local reducer differs from rescreen/input.sha256")
    spec = importlib.util.spec_from_file_location("local_scratch_reducer", HERE/name)
    reducer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reducer)
    return reducer


def controlled_inputs(originals, work, reducer):
    pins = {**TABLES, **SCREEN, **PINS, **reducer.EXPECTED}
    for table, pin in TABLES.items():
        require(digest(originals[table]) == pin, f"Archive registration mismatch: {table}")
        for name, h in manifest(originals[table].read_bytes(), table).items():
            if name not in SKIP:
                require(pins.setdefault(name, h) == h, f"Conflicting source versions: {name}")
    # This per-directory transfer helper is never executed. Its checksum is
    # reproduced from the same substitution in setup.sh and the demand helper.
    pins["store_profiles_addr.py"] = "40806904d22306855b9a110cd35c7c8349e40cd7e0af7092a2de98ad2bb637b1"
    history = HERE.parent/"Qwen3-MoE-Infra67-demand/evidence"
    for name, pin in pins.items():
        src = originals[name]
        require(digest(src) == pin, f"Changed evidence input: {name}")
        local = HERE/name
        if name in ("verify.py","compare.py","validation/audit.py","validation/common.py"):
            local = history/name
        if local.is_file():
            require(digest(local) == pin, f"Local source mismatch: {name}")
            src = local
        elif name.startswith(("formal/", "rescreen/")):
            raise FileNotFoundError(f"Missing local reference: {name}")
        target = work/name
        target.parent.mkdir(exist_ok=True,parents=True)
        with target.open("xb") as out:
            out.write(src.read_bytes())
        require(digest(target)==pin, f"Staging digest mismatch: {name}")
    print("Frozen source and screen inputs:", len(pins), flush=True)


def run(work, script, *args):
    # No import from the download directory. Only digest-checked code and
    # explicitly selected data enter this directory. Never call --run.
    bootstrap = ("import os,sys,runpy; sys.path[:0]=[os.path.abspath('rescreen'),os.getcwd()]; "
                 "sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name='__main__')")
    subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", bootstrap,
                    "rescreen/"+script, *args], cwd=work, check=True)


def read_state(file):
    raw = file.read_bytes()
    state = json.loads(raw)
    require(raw == (json.dumps(state,indent=2,allow_nan=False)+"\n").encode("utf8"),
            f"Noncanonical or duplicate JSON fields: {file.name}")
    return state


def attempts(state, group, verdict, reducer, diagnostic=False):
    """Walk every trial, including aborted pairs, in the registered sequence."""
    arms = reducer.GROUPS[group]
    end = "profile2" if diagnostic else END_BLOCK[verdict]
    spec = {}
    for key, (mode, order) in reducer.plan(arms).items():
        if not diagnostic or mode=="profile":
            spec[key] = (mode,order)
        if key==end:
            break
    require(list(state["blocks"])==list(spec), f"Wrong terminal block: {group}/{end}")
    pending = iter(state["attempts"])
    for key, (mode,order) in spec.items():
        block = state["blocks"][key]
        require(1<=block["trial"]<=3, f"Retry budget: {key}")
        for i in range(1,block["trial"]+1):
            rec = next(pending,None)
            final = i == block["trial"]
            names = reducer.leg_names(group,key,i,order)
            if diagnostic:
                names = ["diag_"+n for n in names]
            require(rec and rec["block"]==key and rec["trial"]==i and rec["order"]==order
                    and rec["names"]==names and
                    ((final and rec==block and rec["status"]=="accepted") or
                     (not final and rec["status"]=="excluded" and rec.get("reason"))),
                    f"Unaccounted trial: {group}/{key}/{i}")
            yield rec,mode,final
    require(next(pending,None) is None, f"Unexpected trailing attempts: {group}")


class Replay:
    def __init__(self, originals, work, reducer):
        self.src, self.work, self.reducer = originals,work,reducer
        self.report = json.loads(originals["pack_report.json"].read_bytes())["runs"]
        self.raw = manifest(originals["traces.sha256"].read_bytes(), "traces.sha256")
        # Inspection and Level2 runs were already replayed by replay_scratch.py.
        self.seen = (set(RUNS) | {"gb","gs"}) - {*SHORT,"vb1","vs","vb2"}
        self.previous = None
        self.rejected = 0
        self.csv_count = 0
        self.measured_profiles = 0
        self.model = None
        frozen = manifest((work/"frozen.sha256").read_bytes(), "frozen.sha256")
        self.weights = {Path(p).name:h for p,h in frozen.items() if p.startswith("weights/")}
        self.config = frozen["workload/configs/customer_proxy.json"]

    def stage(self, name, target=None):
        path = self.work/(target or name)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as out:
            out.write(self.src[name].read_bytes())
        return path

    def profile(self, prefix, rank):
        for kind in ("step_trace_time.csv", f"profiler_info_{rank}.json",
                     "kernel_details.csv", "trace_view.json"):
            raw = kind in ("kernel_details.csv","trace_view.json")
            matches = [p for p in (self.raw if raw else self.src)
                       if p.startswith(prefix+"profile/") and p.endswith("/"+kind)]
            require(len(matches)==1, f"Missing or duplicate {prefix}{kind}")
            if not raw:
                self.stage(matches[0],prefix+"profile/"+kind)
        self.measured_profiles += 1

    def leg(self, name, arm, mode):
        require(name not in self.seen, f"Reused run: {name}")
        self.seen.add(name)
        info = self.report[name]
        require(info["status"]=="0" and not info["excluded"] and not info["missing"]
                and info["mode"]==mode and info["variant"]=="sc"+arm
                and not any(t in self.src for t in (name+"/exclude.json", name+".exclude")),
                f"Invalid accepted run: {name}")
        for ext in (".before",".after",".devices",".exit",".log"):
            self.stage(name+ext)
        for ext in (".before", ".after"):
            data = (self.work/(name+ext)).read_text(encoding="utf8",errors="replace")
            require(data.count("No process in device")==2 and "DEVICE_BUSY" not in data and
                    all(re.search(fr"(?m)^\s*3\s+{i}\s+{i+6}\s+{i+6}\b",data) for i in (0,1)),
                    f"Device boundary check failed: {name}{ext}")
        start, end = [datetime.fromisoformat(self.src[name+ext].read_text(encoding="utf8").splitlines()[0])
                      for ext in (".before",".after")]
        require(start<=end and (self.previous is None or self.previous<=start), f"Nonserial run: {name}")
        self.previous = end
        for i in (0,1):
            prefix = name+f"/rank00{i}/"
            for file in ("runtime.json","metrics.json","deepspeed.json","moe_config.json"):
                self.stage(prefix+file)
            model = json.loads(self.src[prefix+"moe_config.json"].read_bytes())
            if self.model is None:
                self.model = model
            runtime = json.loads(self.src[prefix+"runtime.json"].read_bytes())
            require(model == self.model and runtime["checkpoint_sha256"] == self.weights
                    and runtime["model_config_sha256"] == self.config,
                    f"Model changed: {prefix}")
            for file, expected in (("phases.json", "phase"), ("samples.npz","audit")):
                require((prefix+file in self.src)==(mode==expected), f"Wrong diagnostics: {prefix}{file}")
                if mode==expected:
                    self.stage(prefix+file)
            if mode=="profile":
                self.profile(prefix,i)

    def excluded(self, rec, mode, baseline):
        """Verify retained markers and recalculate host and drift exclusions."""
        self.rejected += 1
        names = rec["names"]
        for name,arm in zip(names,rec["order"]):
            require(name not in self.seen, f"Reused rejected run: {name}")
            if name not in self.report:
                # A failed first leg can prevent the second from starting.
                remains = {k for k in self.src if k.startswith((name+"/",name+"."))}
                if remains == {name+".wait"}:
                    require(rec["reason"]=="not admitted" and
                            b"Still busy, no training started." in self.src[name+".wait"].read_bytes(),
                            f"Unexpected admission failure: {name}")
                else:
                    require(not remains, f"Orphaned run: {name}")
                continue
            self.seen.add(name)
            marker = name+"/exclude.json"
            info = self.report[name]
            require(self.src[name+".exit"].read_text().strip()==info["status"] and
                    info["excluded"]==(marker in self.src), f"Exclusion status mismatch: {name}")
            if info["status"]=="0":
                require(info["mode"]==mode and info["variant"]=="sc"+arm and not info["missing"],
                        f"Excluded run definition mismatch: {name}")
            if marker in self.src:
                require(read_state(self.src[marker]) == rec, f"Rejected trial mismatch: {name}")
            else:
                require(info["status"]!="0", f"Missing exclusion marker: {name}")
        if "end_mtime" in rec:
            values = []
            for name,k in zip(names,rec["order"]):
                seconds = []
                for rank in (0,1):
                    file = self.stage(f"{name}/rank00{rank}/metrics.json")
                    seconds.append(json.loads(file.read_bytes())["synchronized_seconds"])
                values.append(dict(arm=k,ms=max(seconds)*1000/50))
            drift = self.reducer.assess(rec["block"],mode,values,baseline)
            _,_,issue = self.reducer.host_health(self.work,names,rec["end_mtime"])
            require(rec.get("health_failure")==issue and rec["reason"]==" | ".join(x for x in (drift,issue) if x),
                    f"Exclusion not reproduced: {rec['block']}")
        else:
            print("Retained exclusion without a complete timing window:", names,rec["reason"],flush=True)

    def trials(self, state, group, verdict, diagnostic=False):
        baseline = {}
        for rec,mode,final in attempts(state,group,verdict,self.reducer,diagnostic):
            if not final:
                self.excluded(rec,mode,baseline)
                continue
            rows = []
            for name,arm in zip(rec["names"],rec["order"]):
                self.leg(name,arm,mode)
                if "_" in rec["block"]:
                    seconds = [json.loads(self.src[f"{name}/rank00{i}/metrics.json"].read_bytes())
                               ["synchronized_seconds"] for i in (0,1)]
                    rows.append(dict(arm=arm,ms=max(seconds)*1000/50))
            if rows:
                baseline[mode,rec["order"][0]] = rows

    def rescreen(self):
        for name in ("gb.log","gs.log","health.csv","guard.status","audit.status",
                     "sample.status","short.status","pmu.status","formal.status","after_pmu.status"):
            self.stage(name)
        require(self.src["pmu.status"].read_bytes().strip()==b"0" and
                int(self.src["after_pmu.status"].read_bytes())!=0, "Wrong original screening status")
        print("Formal launcher exit:", int(self.src["formal.status"].read_bytes()), flush=True)
        for name in ("vb1","vs","vb2"):
            self.leg(name,name[1],"audit")
        for name in SHORT:
            self.leg(name,name[-1],"short")
        run(self.work,"clean.py","--check")
        self.csv_count += 3

    def check_data(self, path, original):
        require(path.read_bytes()==self.src[original].read_bytes(), f"Replay mismatch: {original}")
        if original.endswith(".csv"):
            self.csv_count += 1

    def diagnostic(self, group, verdict):
        base = f"diag_{group}_level0"
        found = {s for s in self.src if s.startswith(base) and "/" not in s and
                 s.endswith((".csv",".json"))}
        expected = {base+x for x in (".json","_steps.csv","_levels.csv")}
        if verdict!="input_confounded":
            require(not found, f"Unexpected diagnostics: {group}")
            return
        require(found==expected, f"Incomplete diagnostic: {group}")
        state = read_state(self.stage(base+".json"))
        self.trials(state,group,verdict,diagnostic=True)
        out = "replayed_"+group
        run(self.work,"diag_level0_sc.py","--group",group,"--replay","--out",out)
        for tag in ("steps","levels"):
            name = f"{base}_{tag}.csv"
            self.check_data(self.work/out/name,name)
        print(f"{group}: matched diagnostic Level0 only, formal verdict unchanged", flush=True)

    def group(self, group):
        state = read_state(self.stage(f"paired_{group}.json"))
        require(state["group"]==group and state["arms"]==self.reducer.GROUPS[group],
                f"Unexpected arms: {group}")
        prefix = f"paired_{group}_"
        found = {s for s in self.src if s.startswith(prefix) and "/" not in s and s.endswith(".csv")}
        require(found <= {prefix+k+".csv" for k in FORMAL_CSV}, f"Unexpected table: {group}")
        for name in sorted(found):
            self.stage(name)
        with (self.work/(prefix+"summary.csv")).open(encoding="utf8",newline="") as f:
            row, = csv.DictReader(f)
        verdict = row["verdict"]
        require(verdict in END_BLOCK, f"Nonterminal verdict: {group}/{verdict}")
        self.trials(state,group,verdict)
        # The registered reducer re-creates every CSV byte in memory. It also
        # rejects missing nonempty tables and any files for empty results.
        run(self.work,"paired_summary_sc.py",group,"--check-only")
        self.csv_count += len(found)
        self.diagnostic(group,verdict)
        return verdict

    def all(self):
        self.rescreen()
        bs = self.group("bs")
        direct = "unmeasured"
        if "paired_direct.json" in self.src:
            require(bs==PASS, "Direct requires a successful BS group")
            for name in ("va1","va2"):
                self.leg(name,"a","audit")
            run(self.work,"audit_direct.py")
            self.check_data(self.work/"audit_direct.json","audit_direct.json")
            direct = self.group("direct")
        else:
            extra = [p for p in self.src if p.startswith(("va1.","va2.","va1/","va2/",
                     "paired_direct_","diag_direct_")) or p=="audit_direct.json"]
            require(not extra, f"Unregistered direct evidence: {extra[:5]}")
        exits = {n[:-5] for n in self.src if "/" not in n and n.endswith(".exit")}
        require(self.seen==exits==set(self.report), "Incomplete or unexpected run inventory: "
                + str(sorted((self.seen^exits) | (exits^set(self.report)))))
        print("FORMAL_REPLAY_OK",f"bs={bs}",f"direct={direct}",f"CSV={self.csv_count}",
              f"level0_rank_profiles={self.measured_profiles}",f"excluded_pairs={self.rejected}",
              f"all_archived_exits={len(exits)}")
        print("Replay consistency only. A screen pass still requires human review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE,help="Archive and evidence directory")
    parser.add_argument("--archives-sha256",required=True,help="Digest of archives.sha256")
    parser.add_argument("--manifest-sha256",required=True,help="Digest of refs/traces.sha256")
    args = parser.parse_args()
    require(args.manifest_sha256.lower()==SCREEN["refs/traces.sha256"],"Wrong Level2 manifest")
    reducer = registration()
    originals = evidence_files(absolute(args.root),args.archives_sha256.lower(),
                               args.manifest_sha256.lower())
    with tempfile.TemporaryDirectory(prefix="scratch-formal-") as tmp:
        work = Path(tmp)
        controlled_inputs(originals,work,reducer)
        Replay(originals,work,reducer).all()


if __name__ == "__main__":
    main()
