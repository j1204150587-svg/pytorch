"""Run from the completed scratch scheduling experiment directory, with Python 3.9+.

    python3 -B pack_memlink.py --dry-run
    python3 -B pack_memlink.py --strict
    sha256sum -c archives.sha256

Extract results.tgz into a fresh local evidence/ and keep traces.tgz beside
that directory. Each archive has its own SHA-256 manifest. Both include
traces.sha256. Reducers can stream raw files by RUN/rankNNN/... unchanged.
pack_report.json in results.tgz lists successes, failures and missing files.
--strict reports incomplete successful runs AFTER preserving the evidence.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
from pathlib import Path


RAW = {"trace_view.json", "kernel_details.csv", "api_statistic.csv", "task_time.csv",
       "operator_details.csv", "communication.json", "communication_matrix.json"}
SOURCE = {".py", ".sh", ".patch", ".diff", ".inc", ".md", ".h", ".cpp", ".c", ".asm"}
TEXT = {".jsonl", ".csv", ".json", ".log", ".out", ".before", ".after", ".devices",
        ".wait", ".exit", ".status", ".sha256", ".err", ".stderr", ".stdout", ".exclude"}
FAILURES = {"interrupted", "excluded", "failed", "rejected"}
FOLDERS = {"memlink", "confirm","rescreen","probe","scpmu","formal", "overlay", "obs", "workload", "refs", "dev", "validation"} | FAILURES
SKIP = {"__pycache__", "deps", "five", "weights", "ascend-logs", "build", "venv",
        "site-packages", "node_modules", "checkpoints", "env", "credentials", "secrets"}
GENERATED = {"archives.sha256", "results.sha256", "traces.sha256", "pack_report.json",
             "checksums.sha256", "trace.sha256", "pack.out", "pack.log", "pack_results.out",
             "pack_results.log", "pack.status", "pack_results.status"}
PRIVATE = re.compile(r"(^|[._-])(auth|credentials?|password|passwd|secrets?|tokens?|"
                     r"api[_-]?key|private[_-]?key|environment|env|id_rsa|id_ed25519)($|[._-])", re.I)
SECRET = re.compile(rb"""(?ix)
    -----BEGIN[ A-Z]*PRIVATE[ ]KEY----- | (?:https?|ssh)://[^\s/:@]+:[^\s/@]+@
    | \bauthorization\s*[:=]\s*(?:basic|bearer)\s+\S+
    | \b(?:password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key|hf_token|
           github_token|aws_secret_access_key)["']?\s*[:=]\s*["']?[A-Za-z0-9_+/%!@-]{4,}
""")
MODE = re.compile(rb"^variant\s+(\S+)\s+[01]{5}\s+mode\s+(\w+)", re.M)
RANKS = ("rank000", "rank001")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def files(folder):
    """Walk only selected subtrees. Never descend through a dependency link."""
    if folder.is_symlink() or not folder.is_dir():
        return
    for root, dirs, names in os.walk(folder, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".")
                   and not PRIVATE.search(d) and not (Path(root) / d).is_symlink()]
        for name in names:
            yield Path(root) / name


def select():
    small, raw, omitted = set(), set(), []
    runs = sorted(f.stem for f in Path(".").glob("*.exit") if not f.is_symlink()
                  and f.is_file() and re.fullmatch(r"[\w.-]+", f.stem) and not f.stem.startswith("."))
    if not runs:
        raise SystemExit("No *.exit files in current directory")

    def include(p):
        if p.is_symlink() or not p.is_file() or p.name.startswith(".") or (p.name in GENERATED and p.as_posix()!="refs/traces.sha256"):
            return
        if PRIVATE.search(p.name) or re.search(r"[\r\n:\\]", p.as_posix()):
            return
        if p.name in RAW and len(p.parts) > 1 and (p.parts[0] in runs or p.parts[0] in FAILURES):
            raw.add(p)
            return
        if "profile" in p.parts and not (p.name == "step_trace_time.csv"
                                         or re.fullmatch(r"profiler_info_\d+\.json", p.name)):
            return
        if p.suffix not in SOURCE | TEXT and p.name not in {
                "revision", "revision67", "samples.npz", "arms.txt", "supp_arms.txt", "exclude.txt"}:
            return
        if p.suffix in {".log", ".out", ".stdout", ".stderr", ".err"} and (
                p.stem not in runs and p.parts[0] not in FAILURES | {"refs"}
                and p.stat().st_size > 16 << 20):
            omitted.append(dict(file=p.as_posix(), reason="large auxiliary log",
                                size=p.stat().st_size, sha256=digest(p)))
            return
        small.add(p)

    for path in Path(".").iterdir():
        include(path)
    for name in set(runs) | FOLDERS | {p.name for p in Path(".").glob("review*")}:
        if name in SKIP or PRIVATE.search(name):
            continue
        for path in files(Path(name)):
            include(path)
    return small, raw, runs, omitted


def inventory(small, raw, runs, omitted):
    report = dict(runs={}, incomplete=[], omitted=omitted, raw_files=len(raw))
    report["retained_failures"] = sorted(p.as_posix() for p in small | raw if p.parts[0] in FAILURES)
    for name in runs:
        exit_path, log = Path(name + ".exit"), Path(name + ".log")
        status = exit_path.read_text().strip() if exit_path in small else ""
        match = MODE.search(log.read_bytes()) if log in small else None
        variant, mode = (x.decode() for x in match.groups()) if match else ("", "unit")
        paths = {f for f in small | raw if f.parts[0] == name}
        missing = []
        required = [log] + [Path(name + suffix) for suffix in (".before", ".after", ".devices")]
        if name in ("gb","gp"):
            mode="private_guard"
            for rank in (0,1):
                marker=f"PRIVATE_GUARD_OK rank={rank} arm={name[1]}".encode()
                if log.read_bytes().count(marker)!=1: missing.append(marker.decode())
        elif match or any(len(p.parts) > 1 and p.parts[1] in RANKS for p in paths):
            for rank in RANKS:
                prefix = Path(name) / rank
                required.extend(prefix / f for f in ("metrics.json", "runtime.json",
                                                     "moe_config.json", "deepspeed.json"))
                if mode=="inspect":
                    required.append(prefix/"pmu.json")
                if mode in {"audit", "phase"}:
                    required.append(prefix / ("samples.npz" if mode == "audit" else "phases.json"))
                if mode in {"level2", "profile", "probe"}:
                    for base in ("trace_view.json", "step_trace_time.csv","kernel_details.csv"):
                        if sum(p.name == base and prefix in p.parents for p in paths) != 1:
                            missing.append(prefix.as_posix() + "/.../" + base)
        missing.extend(p.as_posix() for p in required if p not in small or (p.stat().st_size == 0 and p.suffix != ".stderr"))
        if not status.isdecimal() or (status == "0" and missing):
            report["incomplete"].append(name)
        report["runs"][name] = dict(status=status, variant=variant, mode=mode, missing=missing,
                                    excluded=any(p.name == "exclude.json" for p in paths),
                                    outputs=len(paths), raw_files=len(paths & raw))
    return report


def manifest(hashes):
    return "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)).encode()


def write_archive(stream, label, paths, extra):
    hashes = {}
    with gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=2, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w|") as tar:
        def add(name, data, executable=False):
            info = tarfile.TarInfo(name)
            info.mode = 0o755 if executable else 0o644
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            hashes[name] = hashlib.sha256(data).hexdigest()

        for path in sorted(paths):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Input changed: {path}")
            name = path.as_posix()
            if label == "traces":
                info = tarfile.TarInfo(name)
                info.size = path.stat().st_size
                hashes[name] = digest(path)
                with path.open("rb") as source:
                    tar.addfile(info, source)
            else:
                data = path.read_bytes()
                if path.suffix != ".npz" and SECRET.search(data):
                    raise ValueError(f"Potential credential in {path}, inspect locally")
                add(name, data, path.suffix == ".sh")
        for name, data in extra.items():
            add(name, data)
        table = manifest(hashes)
        add(label + ".sha256", table)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    small, raw, runs, omitted = select()
    report = inventory(small, raw, runs, omitted)
    failed = [n for n, entry in report["runs"].items() if entry["status"] != "0"]
    print("runs", len(runs), "failed", failed, "incomplete", report["incomplete"], flush=True)
    for label, paths in (("results", small), ("traces", raw)):
        print(label, len(paths), "bytes", sum(p.stat().st_size for p in paths), flush=True)
    if not args.dry_run:
        with tempfile.TemporaryDirectory(dir=".") as scratch:
            tmp = Path(scratch)
            extra = {}
            archives = {}
            for label, paths in (("traces", raw), ("results", small)):
                archive = tmp / (label + ".tgz")
                with archive.open("wb") as out:
                    table = write_archive(out, label, paths, extra)
                (tmp / (label + ".sha256")).write_bytes(table)
                archives[archive.name] = digest(archive)
                print(archive.name, archive.stat().st_size, archives[archive.name], flush=True)
                if label == "traces":
                    extra = {"traces.sha256": table,
                             "pack_report.json": json.dumps(report, indent=2, sort_keys=True).encode()}
            (tmp / "archives.sha256").write_bytes(manifest(archives))
            for name in ("traces.tgz", "results.tgz", "traces.sha256", "results.sha256", "archives.sha256"):
                (tmp / name).replace(name)
    if args.strict and report["incomplete"]:
        raise SystemExit("Incomplete results listed above. Check pack_report.json for details.")


if __name__ == "__main__":
    main()
