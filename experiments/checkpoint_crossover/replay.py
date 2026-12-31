"""Offline verification of the two Qwen crossover packages (Python 3.11+).

    python -I -B -X utf8 replay.py --v1-only
    python -I -B -X utf8 replay.py --archives-sha256 HEX --out analysis

HEX must be the independently recorded digest of the SECOND archives.sha256.
Both evidence/ trees must have been unpacked with unpack_verified.py. Use a
separate directory for crosscheck.py --root evidence --out analysis. No output
is written here. Only pinned local analysis sources are loaded, from the exact
bytes checked in memory. No training code or launch script is invoked.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
V1 = HERE / "v1"
RUNS = ["p1b", "p2b", "p1s", "p2s", "c1x", "c2x", "c3x", "c4x"]
FIRST = "dba5696ebfd40945658e04e990694a21a8825690fcdfa3a8386ef78e540d624d"
UNPACK = "d15f2c3e1f9bc19d47ea335f2f7b55f40610579be8bdaf06aa2e936b67a8c18d"
VERIFY = "f4fe092b18fb27830859c084bf227ae2e00503c6f302ceb4ef08f057544e8f91"
COMPARE = "c4565c51e308a34f22d7a7d66a9efb9de58750c87ed70c63706e8d06f976d9f3"
CROSSCHECK = "509bd758d1811311082bb463430dc632dc2362789096e1188ce303435932e82b"
FROZEN = "9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420"
PINS = {
    V1: {
        "pinned.sha256": "75414dde4b3e9e1c95d000854114f8cecb57c763ae3ee2d2938f92a1e48625f5",
        "sources.sha256": "a76acf36e8bda972b3c32a3ece7bc057b8e94cbc1b91441855a49e50b05d2b82",
        "finish.sha256": "3ad5e31646e8e2e089874ce755399a67311dc87e2f4b051ee7a40950a299ee8b",
    },
    HERE: {
        "pinned.sha256": "34b20c588bbc2007473cd7b27ba35f8b7e2556b3a30a4a89571c6260f0c8764f",
        "sources.sha256": "86b209e604c3f00ac0a9b2311e57008f202a466ea09017fb283a6862c12d0f04",
        "finish.sha256": "bff5cd05dcc952a735b835244028dc82a87998e3e39fe98b47245947675b2fec",
        "resume.sha256": "1f91f60e3350f7824b90959d54ef8640d22834eaab8ad1d7362367bae9e6a16c",
    },
}
LIB = "addr_pkg/torch_npu/lib/libtorch_npu.so"
WEIGHTS = ("config.json", "model.safetensors")
# Recorded by sha256sum on the host. These binaries and weights are not downloaded.
REMOTE = {LIB, "probe/self.so", "five/torch_npu/lib/libtorch_npu.so", *("weights/"+n for n in WEIGHTS)}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"SHA-256 mismatch {path}")
    return data


def module(name, path, digest):
    data = checked(path, digest)
    m = ModuleType(name)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(data, str(path), "exec"), m.__dict__)
    return m


def text(path):
    return path.read_text(encoding="utf8")


def load(path):
    return json.loads(path.read_bytes())


def package(u, root, pin):
    ev = root / "evidence"
    reader = u.Reader(u.absolute(root), None, False, 256 << 30)
    receipt = reader.run(pin)
    raw = reader.tables
    info = json.loads(raw["pack_report.json"])
    require(not info["incomplete"] and not info["omitted"] and info["raw_files"] == 0
            and raw["traces.sha256"] == b"", "Expected complete host diagnostics, no profiler")
    local = load(ev / u.REPORT)
    receipt["archives"]["results.tgz"]["extracted"] = True
    # No trace members except the shared empty manifest, even with --extract-traces.
    receipt["archives"]["traces.tgz"]["extracted"] = local["archives"]["traces.tgz"]["extracted"]
    require(receipt == local and not receipt["path_map"], f"Bad unpack receipt {root}")
    files = u.manifest(raw["results.sha256"], "results.sha256")
    require((ev/"results.sha256").read_bytes() == raw["results.sha256"], "Results manifest changed")
    present = {p.relative_to(ev).as_posix() for p in ev.rglob("*") if p.is_file()}
    expected = set(files) | {"results.sha256", u.REPORT}
    require(present == expected, f"Unexpected evidence inventory {present ^ expected}")
    for name, digest in files.items():
        checked(ev/name, digest)
    pins = {}
    for name, digest in {**PINS[root], "frozen.sha256": FROZEN}.items():
        entries = u.manifest(checked(ev/name, digest), name)
        if name not in ("pinned.sha256", "frozen.sha256"):
            checked(root/name, digest)
            for file, value in entries.items():
                checked(root/file, value)
        for file, value in entries.items():
            require(pins.setdefault(file, value) == value, f"Inconsistent pins {file}")
            if file not in REMOTE:
                require(files.get(file) == value, f"Pack vs pre-run SHA-256 {file}")
    setup = text(ev/"setup.out").splitlines()
    for name, digest in (("pinned.sha256", PINS[root]["pinned.sha256"]), ("frozen.sha256", FROZEN)):
        require(f"{digest}  {name}" in setup, f"Missing setup pin {name}")
    return info, pins, u.manifest((ev/"frozen.sha256").read_bytes(), "frozen.sha256")


def idle(path):
    lines = text(path).splitlines()
    for chip in (0, 1):
        fields = ["3", str(chip), str(6+chip), str(6+chip), "Ascend910"]
        require(any(line.split() == fields for line in lines), f"NPU mapping {path}")
    require(sum("No process in device" in line for line in lines) == 2
            and all("DEVICE_BUSY" not in line for line in lines), f"Busy {path}")
    return datetime.fromisoformat(lines[0]).timestamp()


def audit_runs(verify, root, info, pins, frozen):
    ev = root/"evidence"
    first = root == V1
    job = "/job/" + ("q67cross-GaHyqO" if first else "q67cross2-S3claJ")
    names = RUNS[:3] if first else RUNS
    require(set(info["runs"]) == set(names), "Unexpected attempts")
    states = {"setup": "0", "start": "1", "observe": "1"}
    log = text(ev/"observe.out")
    if not first:
        states["resume"] = "0"
        require("AssertionError: p1b" in log and "QMOE_OBSERVERQMOE_OBSERVER  phasephase" in text(ev/"p1b.log"),
                "Missing interleaved stdout and initial review failure")
        log += "\n" + text(ev/"resume.out")
    for key, value in states.items():
        require(text(ev/(key+".status")).strip() == value, key)
    require(re.findall(r"^\S+ start (\w+) \1 phase ", log, re.M) == names, "Start order")
    complete = names[:-1] if first else names
    require(re.findall(r"^\S+ completed (\w+) ", log, re.M) == complete, "Completion order")
    require([line for line in log.splitlines() if line.startswith("CROSS_REVIEW_OK")] ==
            [f"CROSS_REVIEW_OK {complete[:i]} {2*i}" for i in range(1, len(complete)+1)], "Review history")
    bounds = {}
    last = 0
    for n in names:
        failed = first and n == "p1s"
        want = str(int(failed))
        entry = info["runs"][n]
        require(entry["variant"] == n and entry["mode"] == "phase" and not entry["excluded"]
                and entry["status"] == want == text(ev/(n+".exit")).strip()
                and bool(entry["missing"]) == failed, f"Unexpected run status {n}")
        before, after = (idle(ev/f"{n}.{mark}") for mark in ("before", "after"))
        require(last <= before < after, f"Overlapping runs {n}")
        last = after
        monitor = verify.device_summary(ev/(n+".devices"))
        require(monitor["sampling_complete"] and not monitor["external_pids_sampled"], f"Device PIDs {n}")
        bounds[n] = before, after, monitor["device_pids_sampled"]
        lines = text(ev/(n+".log")).splitlines()
        source = "overlay/checkpoint_scratch.py"
        require(all(f"{f}: OK" in lines for f in frozen)
                and f"{pins[source]}  {job}/{source}" in lines
                and f"{pins[LIB]}  {LIB}" in lines and f"variant {n} 00000 mode phase" in lines,
                f"Unverified launch {n}")
        for i in range(2):
            path = ev/n/f"rank00{i}"
            runtime = load(path/"runtime.json")
            require(runtime["checkpoint_sha256"] == {k:frozen["weights/"+k] for k in WEIGHTS}
                    and runtime["model_config_sha256"] == frozen["workload/configs/customer_proxy.json"]
                    and runtime["libtorch_npu"] == {job+"/"+LIB:pins[LIB]}, f"Model or runtime {path}")
            for file in ("metrics.json", "phases.json", "cross.json"):
                require((path/file).is_file() != failed, f"Unexpected output {path/file}")
    if not first:
        require(idle(ev/"refs/final_check.log") >= last, "Final check out of order")
    return bounds


def verify_failure(info):
    ev = V1/"evidence"
    require(not info["retained_failures"] and not (ev/"checked.csv").exists()
            and not (ev/"interval_health.csv").exists(), "Unexpected v1 summary")
    log = text(ev/"p1s.log")
    rows = [json.loads(line.removeprefix("NPU_CKPT_SIDE ")) for line in log.splitlines()
            if line.startswith("NPU_CKPT_SIDE ")]
    require(sorted(r["rank"] for r in rows) == ["0","1"], "Missing failed rank")
    for row in rows:
        rank = row["rank"]
        expected = f"[rank{rank}]: ValueError: ('hits', [868, 28, 56, 0, 0], 0)"
        counter = ("visits", "scratch_write", "join", "unexpected", "fallback",
                   "calls", "demand_activated", "frames")
        require(log.count(expected) == 1 and f"[rank{rank}]:     check(counts==[1036*" in log
                and [row.get("integer_"+k, 0) for k in counter] == [868,28,56,0,0,112,28,28],
                f"Incorrect v1 failure detail rank {rank}")


def as_csv(data):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return stream.getvalue().encode("utf8")


def intervals(ev, bounds):
    # The tar writer zeroes mtimes. Reuse only end_mtime, as recorded on the
    # host. Rebuild the other columns independently from metrics and samples.
    table = ev/"interval_health.csv"
    stored = list(csv.DictReader(io.StringIO(text(table))))
    ends = {(r["run"], r["rank"]):float(r["end_mtime"]) for r in stored}
    samples = defaultdict(list)
    for r in csv.DictReader(io.StringIO(text(ev/"health.csv"))):
        if r.get("kernel_ticks"):
            r["t"] = datetime.fromisoformat(r["local_time"]).timestamp()
            samples[r["run"], r["worker"]].append(r)
    expected = {(n, str(rank)) for n in RUNS for rank in range(2)}
    require(set(samples) == set(ends) == expected and len(stored) == 16, "Health inventory")
    def clock(t):
        return datetime.fromtimestamp(t, timezone(timedelta(hours=8))).strftime("%H:%M:%S")
    result = []
    pids = defaultdict(set)
    for (run, rank), rows in samples.items():
        end = ends[run, rank]
        path = ev/run/("rank00"+rank)
        duration = load(path/"metrics.json")["synchronized_seconds"]
        start = end-duration
        before, after, allowed = bounds[run]
        require(before <= start < end < after+1, f"Health anchor outside run {run} rank {rank}")
        arr = [r for r in rows if start+5 <= r["t"] <= end-5]
        require(len(arr) >= 2 and all(a["t"] < b["t"] for a,b in zip(arr, arr[1:])), "Health window")
        # Independent check against the PMU probe's host wall-clock stamps.
        # health.csv is rounded down to whole seconds. No file mtime is used.
        steps = load(path/"cross.json")["steps"]
        lo, hi = steps[10]["before"][0]/1e9, steps[59]["done"][15]/1e9
        require(before <= lo <= arr[0]["t"] and arr[-1]["t"]+1 <= hi <= end,
                f"Samples outside PMU measurement span {run} rank {rank}")
        observed = {r["pid"] for r in arr}
        require(len(observed)==1 and observed <= set(allowed) and not pids[run] & observed,
                f"Unexpected sampled PID {run} rank {rank}")
        pids[run].update(observed)
        def delta(k):
            return int(arr[-1][k]) - int(arr[0][k])
        result.append(dict(run=run, rank=rank, end_mtime=end, sec=round(duration,3),
            start_utc8=clock(start), end_utc8=clock(end), n=len(arr),
            start_sample=arr[0]["local_time"], end_sample=arr[-1]["local_time"],
            start_faults=arr[0]["major_faults"], faults=delta("major_faults"),
            read_MiB=round(delta("io_read")/1048576,3), D=sum(r["state"]=="D" for r in arr),
            user_ticks=delta("user_ticks"), sys_ticks=delta("kernel_ticks"),
            node6_free_MiB=min(int(r["node6_free_kb"]) for r in arr)//1024,
            node6_inactive_file_MiB=min(int(r["node6_inactive_file_kb"]) for r in arr)//1024))
    require(as_csv(result)==table.read_bytes(), "interval_health.csv differs")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--v1-only", action="store_true", help="Only audit the aborted package")
    group.add_argument("--archives-sha256", help="External SHA-256 of the second archives.sha256")
    parser.add_argument("--out", type=Path, default=HERE/"analysis", help="Existing crosscheck output")
    args = parser.parse_args()
    require(__debug__ and sys.flags.isolated and sys.dont_write_bytecode, "Run python -I -B without -O")
    require(sys.version_info >= (3,11), "Python 3.11+ required")
    if not args.v1_only:
        require(re.fullmatch("[0-9a-fA-F]{64}", args.archives_sha256), "Expected external SHA-256")
    u = module("unpack_verified", HERE/"unpack_verified.py", UNPACK)
    info, pins, frozen = package(u, V1, FIRST)
    verify = module("verify", V1/"evidence/verify.py", VERIFY)
    module("compare", V1/"evidence/compare.py", COMPARE)
    module("design", V1/"design.py", pins["design.py"])
    initial = module("review_v1", V1/"review.py", pins["review.py"])
    previous = audit_runs(verify, V1, info, pins, frozen)
    require(len(initial.review(V1/"evidence", RUNS[:2])) == 4, "Initial controls")
    verify_failure(info)
    print("V1_OK aborted after p1b,p2b at p1s step 0 on both ranks: visits=868 expected=1036. All v1 excluded.")
    if args.v1_only:
        return

    ev = HERE/"evidence"
    info, pins, frozen = package(u, HERE, args.archives_sha256)
    retained = ("observe.out", "p1s.log", "p1s.exit")
    require(set(info["retained_failures"]) == {"failed/v1/"+name for name in retained}, "Failure inventory")
    for name in retained:
        require((ev/"failed/v1"/name).read_bytes() == (V1/"evidence"/name).read_bytes(), name)
    bounds = audit_runs(verify, HERE, info, pins, frozen)
    require(previous["p1s"][1] <= bounds["p1b"][0], "v2 must start again after v1")
    module("design", HERE/"design.py", pins["design.py"])
    review = module("review2", HERE/"review2.py", pins["review2.py"])
    results = review.review(ev, RUNS)
    require(len(results)==16 and as_csv(results)==(ev/"checked.csv").read_bytes(), "checked.csv differs")
    print("V2_CHECKED_OK 16 rank-runs, 60 steps each, visits=868 per active step, skipped=0")
    health = intervals(ev, bounds)
    print("V2_HEALTH_OK 16 windows, archived end_mtime anchors, 5 s margins, min samples", min(r["n"] for r in health))
    analyzer = module("crosscheck", HERE/"crosscheck.py", CROSSCHECK)
    original = sys.argv
    try:
        sys.argv = ["crosscheck.py", "--root", str(ev), "--out", str(args.out), "--check"]
        analyzer.main()
    finally:
        sys.argv = original
    print("REPLAY_OK v2 only, diagnostic data only. Weights and binaries checked by archived host records.")


if __name__ == "__main__":
    main()
