"""Verify the paired pack_results.py downloads on Windows or Linux (Python 3.9+).

    python -B -X utf8 unpack_verified.py .
    python -B -X utf8 unpack_verified.py . --check-only
    python -B -X utf8 unpack_verified.py . --extract-traces --out evidence_full

The default reads and hashes every trace but only extracts results.tgz.
Use --archives-sha256 HEX to pin the downloaded archives.sha256 to its
digest from a trusted source. Local checksums alone establish consistency.
The original manifests are preserved verbatim. evidence/unpack_verified.json
maps changed paths only, relative to evidence/. Unlisted paths are identical.
No scripts in the download are run. After validating the source, recompute with

    python -B -X utf8 paired_summary.py tail --root evidence --out recalculated
    python -B -X utf8 formal_evt/paired_summary_evt.py evt3 --root evidence --out recalculated
"""
import argparse
from contextlib import nullcontext
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import zlib


CHUNK = 1 << 20
MAX_META = 64 << 20
REPORT = "unpack_verified.json"
OUTER = "archives.sha256"
RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|CLOCK\$|(?:COM|LPT)[0-9¹²³])", re.I)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def components(name):
    parts = name.split("/")
    require(len(parts) <= 128 and all(p not in ("", ".", "..") for p in parts)
            and not re.search(r"[\\:\x00-\x1f]", name), f"Unsafe archive path {name!r}")
    name.encode("utf8", "strict")
    return parts


def safe_component(part):
    # Escape '%' itself so that a real '%63on' cannot collide with 'con'.
    # '~' can reference an automatically created 8.3 alias on Windows.
    text = re.sub(r'[%~<>"|?*]', lambda m: f"%{ord(m[0]):02X}", part)
    if RESERVED.fullmatch(part.partition(".")[0].rstrip(" ")):
        text = f"%{ord(text[0]):02X}" + text[1:]
    end = text.rstrip(" .")
    text = end + "".join(f"%{ord(c):02X}" for c in text[len(end):])
    if len(text.encode("utf-16-le")) > 510 or len(text.encode("utf8")) > 255:
        return "%long-" + hashlib.sha256(part.encode()).hexdigest()
    return text


class Paths:
    """Reject aliases, duplicate members and file/directory conflicts on every OS."""

    def __init__(self):
        self.used = {}
        self.files = set()
        self.changed = {}
        self.claim(REPORT)

    def claim(self, name):
        parts = components(name)
        result = []
        for i, part in enumerate(parts, 1):
            result.append(safe_component(part))
            local = "/".join(result)
            key = local.upper().casefold()
            is_dir = i < len(parts)
            item = ("/".join(parts[:i]), is_dir)
            old = self.used.setdefault(key, item)
            require(old == item and (is_dir or name not in self.files), f"Path collision {name!r}")
        self.files.add(name)
        if local != name:
            self.changed[name] = local
        return local


def manifest(data, label):
    require(len(data) <= MAX_META and (not data or data.endswith(b"\n")), f"Invalid {label}")
    entries = {}
    for row in data.decode("utf8").split("\n")[:-1]:
        match = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)", row.removesuffix("\r"))
        require(match, f"Invalid entry in {label}")
        digest, name = match.groups()
        components(name)
        require(name not in entries, f"Duplicate entry in {label} for {name!r}")
        entries[name] = digest.lower()
    return entries


def read_small(path):
    with path.open("rb") as file:
        data = file.read(MAX_META + 1)
    require(len(data) <= MAX_META, f"Oversized metadata {path}")
    return data


def verify_hashes(actual, expected, label):
    for name in actual.keys() | expected.keys():
        require(actual.get(name) == expected.get(name), f"Missing, extra or damaged {label} member {name!r}")


class Reader:
    def __init__(self, src, dst, extract_traces, max_bytes):
        self.src = src
        self.dst = dst
        self.extract_traces = extract_traces
        self.remaining = max_bytes
        self.names = Paths()
        self.tables = {}
        self.report = {}

    def archive(self, label, expected):
        filename = label + ".tgz"
        own = label + ".sha256"
        hashes = {}
        total = 0
        write = self.dst is not None and (label == "results" or self.extract_traces)
        with (self.src / filename).open("rb") as raw:
            digest = hashlib.sha256()
            for block in iter(lambda: raw.read(CHUNK), b""):
                digest.update(block)
            require(digest.hexdigest() == expected, f"Outer digest mismatch for {filename}")
            raw.seek(0)
            print("Outer SHA-256 OK", filename, expected, flush=True)
            # Sequential reads through gzip also check its trailer and CRC.
            with gzip.GzipFile(fileobj=raw, mode="rb") as gz, tarfile.open(fileobj=gz, mode="r:") as tar:
                for member in tar:
                    name = member.name
                    require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and member.sparse is None
                            and not member.linkname, f"Non-regular member {name!r}")
                    require(name not in hashes and len(hashes) < 250000, f"Duplicate or excessive members {name!r}")
                    require(0 <= member.size <= self.remaining, f"Size budget exceeded by {name!r}")
                    self.remaining -= member.size
                    total += member.size
                    # The only intentional cross-archive duplicate is a copy of
                    # traces.sha256. Compare it byte for byte without rewriting.
                    shared = label == "traces" and name == "traces.sha256"
                    local = name if shared else self.names.claim(name)
                    target = None
                    if write and not shared:
                        target = self.dst / local
                        target.parent.mkdir(parents=True, exist_ok=True)
                    meta = name in (own, "traces.sha256", "pack_report.json")
                    if meta:
                        require(member.size <= MAX_META, f"Oversized {name}")
                        buf = bytearray()
                    h = hashlib.sha256()
                    with tar.extractfile(member) as inp, (target.open("xb") if target else nullcontext()) as out:
                        count = 0
                        for block in iter(lambda: inp.read(CHUNK), b""):
                            h.update(block)
                            count += len(block)
                            if out is not None:
                                out.write(block)
                            if meta:
                                buf.extend(block)
                    require(count == member.size, f"Truncated member {name!r}")
                    hashes[name] = h.hexdigest()
                    if meta:
                        if shared:
                            require(self.tables.get(name) == buf, "Different copies of traces.sha256")
                        else:
                            self.tables[name] = bytes(buf)
                # pack_results.py writes a single tar stream with zero padding.
                tail = gz.read(2 * tarfile.RECORDSIZE)
                require(tar.offset > 0 and gz.tell() - tar.offset >= 1024 and
                        len(tail) < 2 * tarfile.RECORDSIZE and not any(tail), f"Invalid tar end in {filename}")
        require(own in hashes and "traces.sha256" in hashes, f"Missing inner manifest in {filename}")
        del hashes[own]
        verify_hashes(hashes, manifest(self.tables[own], own), label)
        sidecar = self.src / own
        if sidecar.exists():
            require(read_small(sidecar) == self.tables[own], f"Different copy of {own} beside archives")
        if label == "results":
            require("pack_report.json" in hashes, "Missing pack_report.json")
            manifest(self.tables["traces.sha256"], "traces.sha256")
        print("Inner SHA-256 OK", filename, len(hashes), "members plus manifest,", total, "bytes", flush=True)
        self.report[filename] = dict(sha256=expected, members=len(hashes)+1, bytes=total, extracted=write)

    def run(self, pin):
        outer = read_small(self.src / OUTER)
        sha = hashlib.sha256(outer).hexdigest()
        require(not pin or sha == pin.lower(), f"Wrong {OUTER} digest")
        hashes = manifest(outer, OUTER)
        require(set(hashes) == {"results.tgz", "traces.tgz"}, f"Unexpected inventory in {OUTER}")
        for label in ("results", "traces"):
            self.archive(label, hashes[label + ".tgz"])
        info = json.loads(self.tables["pack_report.json"])
        require(isinstance(info, dict) and isinstance(info.get("runs"), dict)
                and isinstance(info.get("incomplete"), list), "Invalid pack_report.json")
        require(info.get("raw_files") == self.report["traces.tgz"]["members"] - 1, "Raw file count differs")
        result = dict(archives_sha256=sha, archives=self.report, runs=len(info["runs"]),
                      incomplete=info["incomplete"], path_map=self.names.changed)
        if self.dst is not None:
            with (self.dst / REPORT).open("x", encoding="utf8", newline="\n") as fp:
                json.dump(result, fp, ensure_ascii=False, indent=2, sort_keys=True)
                fp.write("\n")
        return result


def absolute(path):
    # Use extended Win32 paths for the profiler's long nested directory names.
    text = os.path.abspath(path)
    if os.name == "nt" and not text.startswith("\\\\?\\"):
        text = "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text
    return Path(text)


def unpack(src, out=None, extract_traces=False, pin=None, max_gib=256):
    src = absolute(src)
    require(max_gib > 0, "Size limit must be positive")
    if out is None:
        return Reader(src, None, False, max_gib << 30).run(pin)
    out = absolute(out)
    require(not os.path.lexists(out), f"Use a fresh output directory, {out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".verify-") as temp:
        stage = Path(temp) / "evidence"
        stage.mkdir()
        report = Reader(src, stage, extract_traces, max_gib << 30).run(pin)
        require(not os.path.lexists(out), f"Output already exists {out}")
        stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", type=Path, default=Path("."),
                        help="directory containing archives.sha256, results.tgz and traces.tgz")
    parser.add_argument("--out", type=Path, help="new directory (default SOURCE/evidence)")
    parser.add_argument("--archives-sha256", help="trusted digest of archives.sha256")
    parser.add_argument("--max-gib", type=int, default=256, help="combined uncompressed file budget")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract-traces", action="store_true", help="also extract all verified trace files")
    mode.add_argument("--check-only", action="store_true", help="verify both archives without writing files")
    args = parser.parse_args()
    if args.check_only and args.out:
        parser.error("--check-only does not create an output directory")
    out = None if args.check_only else args.out or args.source / "evidence"
    try:
        report = unpack(args.source, out, args.extract_traces, args.archives_sha256, args.max_gib)
    except (ValueError, OSError, EOFError, tarfile.TarError, zlib.error) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print("Verified", report["runs"], "runs,", len(report["path_map"]), "mapped paths")
    if report["incomplete"]:
        print("WARNING: pack_report lists incomplete runs", report["incomplete"])
    if out:
        print("Published", out, "metadata and path map", out / REPORT)


if __name__ == "__main__":
    main()
