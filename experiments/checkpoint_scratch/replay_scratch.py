"""Check unpack_verified.py output, then replay the B/S screening runs in isolation.

Run with Python 3.11+ and NumPy. Pass the two independent SHA-256 values
from the acquisition log. Use l2/analyze.py separately for timeline analysis.
"""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True
from unpack_verified import Paths, absolute, manifest, require

ROOT = Path(__file__).resolve().parent
PINS = {
    "cpu.py": "1706bb53a1f80decad91df0877d9ac0e48f066c61483d5403b709fbc7f6009ed",
    "pmu_plan.md": "72a006cdaff7b98aac63f74b1c36143e3cbdc67bac504c4b7f7a673e01d03a8a",
    "pmu.sh": "a77702c0d44481d23f4bec68d57d686e930f02fa9965c137e8bbccf816af9428",
    "probe/measure.py": "3621e85ebc1db0099fd738afd0b8a62214ebd7edf38f40b5131105f57f9ac121",
    "probe/sitecustomize.py": "4d7a27a01c8fe78ebce189f63eb72f6d42ea5d2d3e51510bacfc0712edea90a1",
    "probe/self.c": "ba14e617dedad8de5d3b59a0b466bf3a825e6e15f2ffd7422db90f35bd660357",
    "validate.py": "84a4924fae43d14c49dcfc24a4697ee3895e7d593c56762d55b300ec5beea16e",
    # These four dependencies came unchanged from demand/evidence.
    "compare.py": "c4565c51e308a34f22d7a7d66a9efb9de58750c87ed70c63706e8d06f976d9f3",
    "verify.py": "f4fe092b18fb27830859c084bf227ae2e00503c6f302ceb4ef08f057544e8f91",
    "validation/audit.py": "cf367d53d86cc0d240d4e961a2f79d1b5d0cff4223b4f98107275f7ad723484e",
    "validation/common.py": "a0537cfc3502eee17162cd786d308afa277979db2758098f563dc70926b88016",
}
PROFILES = ("db","ds","d2s","d2b")
RANKS = ("rank000", "rank001")
FILES = ("trace_view.json", "kernel_details.csv", "step_trace_time.csv")
INSPECT = ("m1b","m1s","m2s","m2b")
RUNS = (*INSPECT,"vb1","vs","vb2",*PROFILES,"s1b","s1s","s2s","s2b")
OUTPUTS = ("scpmu/cpu_detail.csv","scpmu/cpu_pairs.csv","hits.csv","numeric.csv","short_scratch.csv","audit_scratch.json")


def digest(path):
    with path.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


def evidence_files(root, archive_pin, profile_pin):
    ev = root / "evidence"
    outer = root / "archives.sha256"
    require(digest(outer) == archive_pin, "Untrusted archive manifest")
    expected = manifest(outer.read_bytes(), outer.name)
    require(set(expected) == {"results.tgz", "traces.tgz"}, "Unexpected archives")
    receipt = json.loads((ev / "unpack_verified.json").read_bytes())
    require(receipt["archives_sha256"] == archive_pin and not receipt["incomplete"]
            and receipt["runs"] >= len(RUNS)+2, "Wrong extraction receipt or incomplete runs")
    for name, checksum in expected.items():
        require(digest(root / name) == checksum == receipt["archives"][name]["sha256"],
                f"Archive changed: {name}")
    # The verified results manifest also pins the duplicate traces manifest.
    # Only results.tgz must be decompressed again, even if the traces are large.
    with tarfile.open(root / "results.tgz", "r:gz") as tar:
        raw = tar.extractfile("results.sha256").read()
    require(raw == (ev / "results.sha256").read_bytes(), "Extracted results manifest changed")
    small = manifest(raw, "results.sha256")
    require("traces.sha256" in small, "Missing trace manifest")
    paths, originals = Paths(), {}
    for name, checksum in small.items():
        file = ev / paths.claim(name)
        require(digest(file) == checksum, f"Evidence changed: {name}")
        originals[name] = file
    traces = manifest(originals["traces.sha256"].read_bytes(), "traces.sha256")
    require(len(traces) + 1 == receipt["archives"]["traces.tgz"]["members"],
            "Inconsistent raw trace inventory")
    for name, checksum in traces.items():
        file = ev / paths.claim(name)
        if receipt["archives"]["traces.tgz"]["extracted"] or file.exists():
            require(digest(file) == checksum, f"Extracted trace changed: {name}")
    report = json.loads(originals["pack_report.json"].read_bytes())
    require(set(report["runs"]) >= set(RUNS)|{"gb","gs"} and not report["incomplete"]
            and all(r["status"] == "0" and not r["missing"] and not r["excluded"]
                    for run,r in report["runs"].items() if run in (*RUNS,"gb","gs")), "Unexpected, failed or excluded runs")
    for key in ("b","s"):
        log=originals["g"+key+".log"].read_bytes()
        for r in (0,1):
            require(log.count(f"SCRATCH_GUARD_OK rank={r} enabled={int(key=='s')}".encode())==1,"missing guard")
    preview_list = root / "refs" / "traces.sha256"
    require(digest(preview_list) == profile_pin, "Untrusted Level2 manifest")
    preview = manifest(preview_list.read_bytes(), "refs/traces.sha256")
    selected = {name: checksum for name, checksum in (small | traces).items()
                if name.split("/")[0] in PROFILES and name.split("/")[-1] in FILES}
    want = {(run, rank, name) for run in PROFILES for rank in RANKS for name in FILES}
    found = {(n.split("/")[0], n.split("/")[1], n.split("/")[-1]) for n in selected}
    require(len(selected) == len(want) and found == want and preview == selected,
            "Level2 preview must match all 24 original file names and SHA-256 values")
    print(f"Verified {len(small)} results, {len(traces)} trace entries, {len(preview)} profile inputs",
          flush=True)
    return originals


def run_replay(originals, scratch):
    # Only copy known code and required data. Do not import or execute the
    # evidence directory, site hooks or any other files from the downloaded tree.
    def stage(name, source=None):
        path = scratch / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write((source or originals[name]).read_bytes())
        return path

    for name, checksum in PINS.items():
        local = ROOT / name if name in ("validate.py","cpu.py","pmu.sh","pmu_plan.md") or name.startswith("probe/") else originals[name]
        require(digest(originals[name]) == checksum == digest(stage(name, local)),
                f"Unexpected replay source: {name}")
    for line in originals["scratch.sha256"].read_text().splitlines():
        expected,name=line.split("  ",1)
        if not name.endswith(".so"):
            require(digest(originals[name])==expected, name)
            if name not in PINS:
                stage(name)
    for name in ("scratch.sha256","probe/pmu.sha256"):
        stage(name)
    for run in RUNS:
        for suffix in (".exit", ".log", ".devices"):
            stage(run + suffix)
        for rank in RANKS:
            base = f"{run}/{rank}/"
            for name in ("metrics.json", "runtime.json", "deepspeed.json"):
                stage(base + name)
            if run in INSPECT:
                stage(base + "pmu.json")
            if run.startswith("v"):
                stage(base + "samples.npz")
            if run in PROFILES:
                [csv] = [p for p in originals if p.startswith(base) and p.endswith("/step_trace_time.csv")]
                stage(base + "step_trace_time.csv", originals[csv])

    bootstrap = ("import runpy,sys,os; sys.path.insert(0,os.getcwd()); "
                 "sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name='__main__')")
    for args in (("validate.py","audit","level2","short"),("cpu.py",)):
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", bootstrap, *args],
                       cwd=scratch, check=True)
    for name in OUTPUTS:
        generated = (scratch / name).read_bytes()
        if name.endswith(".json"):
            # Path.write_text uses the platform newline for audit_scratch.json.
            generated = generated.replace(b"\r\n", b"\n")
        require(generated == originals[name].read_bytes(), f"Recalculation differs: {name}")
    print(f"REPLAY_OK {len(RUNS)} runs and {len(OUTPUTS)} outputs (JSON line endings normalized)")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT, help="Archive and evidence directory")
    cli.add_argument("--archives-sha256", required=True, help="Digest of archives.sha256")
    cli.add_argument("--manifest-sha256", required=True, help="Digest of refs/traces.sha256")
    args = cli.parse_args()
    originals = evidence_files(absolute(args.root), args.archives_sha256.lower(),
                               args.manifest_sha256.lower())
    with tempfile.TemporaryDirectory(prefix="scratch-check-") as tmp:
        run_replay(originals, Path(tmp))


if __name__ == "__main__":
    main()
