"""Offline replay after unpack_verified.py. Requires Python 3.9+ and NumPy.

    python -B -X utf8 recheck.py --root evidence
    python -B -X utf8 recheck.py --root evidence --also rt aj at

Only temporary copies of verified inputs are passed to the original reducers.
The separate Level2 analysis and raw trace archive are outside this check.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PAIRS = ("bj", "rt", "aj", "at")
# Executable inputs are checked independently of the packaged manifest.
SCRIPTS = {
    "review.py": "574761673b1d85c49a8256640f8d2806e521c55ea1176fb875aa127a1bb6dfc5",
    "review_confirmation.py": "082005de58030b0599e2cabcc0a6130825297d40642f793a5b4886b4c34192e1",
    "compare.py": "c4565c51e308a34f22d7a7d66a9efb9de58750c87ed70c63706e8d06f976d9f3",
    "verify.py": "f4fe092b18fb27830859c084bf227ae2e00503c6f302ceb4ef08f057544e8f91",
    "validation_os.py": "7e92c6c753ea21367acef2bcc4ac48edb63b0dcb02a6d422ab030082ef9f6097",
    "validation/audit.py": "cf367d53d86cc0d240d4e961a2f79d1b5d0cff4223b4f98107275f7ad723484e",
    "validation/common.py": "a0537cfc3502eee17162cd786d308afa277979db2758098f563dc70926b88016",
    "guard/cases.py": "916b21a4a965e879e288a714a35e042726dac18bfbdc92e3da07984ef7b8fe96",
    "guard/compare.py": "88107b36733cb84a7e59f96f0d3e6a68184a07f8fcb23243316b55652b1d2691",
    "formal/paired_summary_os.py": "f94b63cc9b8db51db60da0ead11b6b2abdfdab186614c3e1cb391c99cb2adb65",
}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def safe(name):
    check(name and not re.search(r"[:\\\x00-\x1f]", name)
          and all(s not in ("", ".", "..") for s in name.split("/")), ("unsafe path", name))
    return name


class Evidence:
    """Use only manifest-listed members. Check every file actually used."""
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        self.hashes = {}
        self.checked = set()
        for line in (root/"results.sha256").read_text(encoding="utf8").splitlines():
            h, name = line.split("  ", 1)
            check(re.fullmatch("[0-9a-f]{64}", h) and name not in self.hashes, line)
            self.hashes[safe(name)] = h
        receipt = root/"unpack_verified.json"
        self.paths = json.loads(receipt.read_bytes())["path_map"] if receipt.exists() else {}
        self.report = self.load("pack_report.json")

    def get(self, name):
        name = safe(name)
        check(name in self.hashes, ("not in results.sha256", name))
        file = self.root/safe(self.paths.get(name, name))
        if name not in self.checked:
            check(file.is_file() and not file.is_symlink() and self.root in file.resolve().parents, name)
            h = digest(file)
            check(h == self.hashes[name], ("damaged evidence", name))
            if name in SCRIPTS:
                check(h == SCRIPTS[name], ("unexpected reducer source", name))
            self.checked.add(name)
        return file

    def load(self, name):
        return json.loads(self.get(name).read_bytes())

    def copy(self, wd, *names):
        for name in names:
            source = self.get(name)
            path = wd/name
            path.parent.mkdir(exist_ok=True, parents=True)
            if not path.exists():
                shutil.copyfile(source, path)
            check(digest(path) == self.hashes[name], ("staged input mismatch", name))

    def job(self, wd, name, mode):
        item = self.report["runs"][name]
        check(item["status"] == "0" and not item["excluded"] and not item["missing"]
              and item["mode"] == mode and name not in self.report["incomplete"], (name, item))
        self.copy(wd, *(name+suffix for suffix in (".exit", ".devices", ".log", ".before", ".after")))
        check((wd/(name+".exit")).read_text().strip() == "0", name)
        if mode == "transport_probe":
            self.copy(wd, *(f"{name}/{key}{i}.{ext}" for i in (0,1)
                            for key,ext in (("info","json"),("time","csv"))))
        elif mode == "output_guard":
            self.copy(wd, *(f"{name}/rank{i}.{ext}" for i in (0,1) for ext in ("stderr","json")))
        else:
            files = ["metrics.json", "runtime.json", "deepspeed.json"]
            if mode == "audit":
                files.append("samples.npz")
            if mode == "phase":
                files.append("phases.json")
            for i in (0,1):
                prefix = f"{name}/rank00{i}/"
                self.copy(wd, *(prefix+f for f in files))
                if mode == "profile":
                    step, = [p for p in self.hashes if p.startswith(prefix) and p.endswith("/step_trace_time.csv")]
                    self.copy(wd, step)


def run(wd, *cmd):
    env = dict(os.environ)
    for key in ("PYTHONPATH","PYTHONOPTIMIZE","PYTHONSAFEPATH"):
        env.pop(key, None)
    p = subprocess.run([sys.executable, "-B", "-X", "utf8", *cmd], cwd=wd, env=env,
                       capture_output=True, encoding="utf8", errors="replace")
    if p.returncode:
        raise RuntimeError((cmd, p.returncode, p.stdout, p.stderr))
    print("verified", *cmd, flush=True)
    return p.stdout


def exact(expected, actual):
    check(expected.read_bytes() == actual.read_bytes(), ("different output", expected.name))


def compare_json(expected, actual, key=""):
    # Only the floating-point norms in the numeric audit can differ by a
    # last-bit BLAS rounding error across CPU architectures.
    check(type(expected) is type(actual), (key, "type changed"))
    if isinstance(expected, dict):
        check(expected.keys() == actual.keys(), (key, "keys changed"))
        for k in expected:
            compare_json(expected[k], actual[k], key+"/"+k)
    elif isinstance(expected, list):
        check(len(expected) == len(actual), (key, "length changed"))
        for i,(x,y) in enumerate(zip(expected, actual)):
            compare_json(x, y, key+"/"+str(i))
    elif isinstance(expected, float) and key.startswith("/numeric/") and (
            key.endswith("/rel_l2") or "/maxima/" in key):
        check(math.isfinite(expected) and math.isclose(expected, actual, rel_tol=1e-13, abs_tol=0),
              (key, expected, actual))
    else:
        check(expected == actual, (key, expected, actual))


def numeric_csv(expected, actual):
    def read(path):
        with path.open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))
    a,b = read(expected),read(actual)
    check(len(a) == len(b) > 0, "numeric row count")
    for i,(x,y) in enumerate(zip(a,b)):
        check(x.keys() == y.keys(), "numeric columns")
        for k in x:
            if k in ("logits","grad","updated","dense","lookup"):
                check(math.isclose(float(x[k]), float(y[k]), rel_tol=1e-13, abs_tol=0), (i,k,x[k],y[k]))
            else:
                check(x[k] == y[k], (i,k,x[k],y[k]))


def diagnostics(ev, wd):
    ev.copy(wd, *(p for p in SCRIPTS if not p.startswith("formal/")))
    for name in ("scan", "confirm", "matched"):
        ev.job(wd, name, "transport_probe")
    run(wd, "review.py")
    run(wd, "review_confirmation.py")
    for name in ("scan_blocks", "scan_summary", "scan_controls", "confirm_blocks", "confirm_summary"):
        exact(ev.get(name+".csv"), wd/(name+".csv"))
    for name in ("g2b", "g2j"):
        ev.job(wd, name, "output_guard")
    text = run(wd, "guard/compare.py", "g2b", "g2j")
    check(text.splitlines()[-1] == "OUTPUT_GUARD_COMPARE_OK", "guard comparison")
    for name in ("s1b","s1j","s2j","s2b"):
        ev.job(wd, name, "short")
    run(wd, "validation_os.py", "short")
    exact(ev.get("short_os.csv"), wd/"short_os.csv")


def audit(ev, wd, groups):
    # The root report can later refer to an expanded list of pairs. Validate
    # each immutable group snapshot as well as the final root CSVs.
    requests = {}
    snapshots = {}
    for group in groups:
        path = f"paired_{group}.json"
        archive = ev.load(path)["audit"] if path in ev.hashes else f"refs/audit_{group}.json"
        if archive not in ev.hashes:
            check(path not in ev.hashes, ("missing registered audit", archive))
            archive = "audit_os.json"
        original = ev.load(archive)
        check(group in original["pairs"], (group, archive))
        snapshots[group] = archive
        requests.setdefault(tuple(original["pairs"]), set()).add(archive)
    current = ev.load("audit_os.json")
    requests.setdefault(tuple(current["pairs"]), set()).add("audit_os.json")
    for pairs, files in requests.items():
        check(pairs and len(pairs)==len(set(pairs)) and all(p in PAIRS for p in pairs), pairs)
        for a,b in pairs:
            for name in (f"v{a}1", f"v{a}2", f"v{b}"):
                ev.job(wd, name, "audit")
        for file in ("hits_os.csv","numeric_os.csv","audit_os.json"):
            (wd/file).unlink(missing_ok=True)
        run(wd, "validation_os.py", "audit", *pairs)
        output = json.loads((wd/"audit_os.json").read_bytes())
        for name in sorted(files):
            compare_json(ev.load(name), output)
        if "audit_os.json" in files:
            exact(ev.get("hits_os.csv"), wd/"hits_os.csv")
            numeric_csv(ev.get("numeric_os.csv"), wd/"numeric_os.csv")
    return snapshots


def formal(ev, work, group, snapshot):
    manifest = f"paired_{group}.json"
    prefix = f"paired_{group}_"
    expected = {p for p in ev.hashes if p.startswith(prefix) and p.endswith(".csv")}
    if manifest not in ev.hashes:
        check(not expected and not (ev.root/manifest).exists(), ("missing formal manifest", group))
        print("no formal manifest", group, flush=True)
        return
    state = ev.load(manifest)
    check(state["group"] == state["arms"] == group and state["audit"] == snapshot, manifest)
    wd = work/("formal_"+group)
    wd.mkdir()
    ev.copy(wd, manifest, "health.csv", "formal/paired_summary_os.py", "compare.py", "verify.py")
    for p,h in state["pins"].items():
        check(h == ev.hashes.get(p), ("formal input changed", p))
        check(p in SCRIPTS or p in ("watch.py","store_profiles_addr.py","interval_health.py","formal/paired_os.py")
              or p.startswith(("workload/","obs/","overlay/")) or not p.endswith(".py"), p)
        ev.copy(wd, p)
    for key,block in state["blocks"].items():
        mode = key.split("_")[0] if "_" in key else key[:-1]
        check(mode in ("steady","phase","profile"), key)
        for name in block["names"]:
            ev.job(wd, name, mode)
    text = run(wd, "formal/paired_summary_os.py", group, "--root", ".", "--out", "replay")
    out = wd/"replay"
    generated = {p.name for p in out.glob("*.csv")}
    check(generated == expected and prefix+"summary.csv" in generated,
          ("formal output inventory", group, generated ^ expected))
    for name in generated:
        exact(ev.get(name), out/name)
    print(text.strip(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT/"evidence")
    parser.add_argument("--also", choices=PAIRS[1:], nargs="+", default=[])
    args = parser.parse_args()
    groups = list(dict.fromkeys(["bj", *args.also]))
    ev = Evidence(args.root)
    with TemporaryDirectory(prefix="q67-recheck-") as tmp:
        work = Path(tmp)
        check(work.resolve() != ev.root and ev.root not in work.resolve().parents, "use a temp directory outside evidence")
        diagnostics(ev, work)
        snapshots = audit(ev, work, groups)
        for group in groups:
            formal(ev, work, group, snapshots[group])
    print("PASS offline replay", groups, len(ev.checked), "verified evidence files", flush=True)


if __name__ == "__main__":
    main()
