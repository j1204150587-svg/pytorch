"""Replay both acquisition orders with the existing cleanup audit. No change to the original gate."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
AUDIT_HASH = "4201b8d26aac68efa3731852e16019fff8a90820b9718dd275976dcfbad59b46"
if sha256((HERE/"audit.py").read_bytes()).hexdigest() != AUDIT_HASH:
    raise RuntimeError("review audit.py before using a different analyzer")
import audit


def source(path, manifest, archives, runs, lock):
    data = manifest.read_bytes()
    h = sha256(data).hexdigest()
    audit.need(not lock or h == lock, manifest, "manifest digest")
    expected = {}
    keys = set()
    for s in data.decode("utf-8-sig").splitlines():
        digest, name = s.split("  ",1)
        name = name.removeprefix("./")
        p = name.split("/")
        if p[0] not in runs:
            continue
        key = p[0], p[1], p[-1]
        audit.need(key not in keys, "duplicate source", key)
        keys.add(key)
        expected[name] = digest
    need = {(r,k,f) for r in runs for k in ("rank000","rank001")
            for f in ("trace_view.json","step_trace_time.csv","kernel_details.csv")}
    audit.need(keys == need, "required files", keys ^ need)
    seen = set()
    with tarfile.open(path, "r|gz") as arc:
        for entry in arc:
            name = entry.name.removeprefix("./")
            audit.need(entry.isfile() and name in expected and name not in seen, "unexpected member", name)
            item = arc.extractfile(entry).read()
            actual = sha256(item).hexdigest()
            audit.need(actual == expected[name], "file differs", name)
            archives.append(dict(manifest=manifest.name,manifest_sha256=h,file=name,sha256=actual))
            seen.add(name)
            if name.endswith("trace_view.json"):
                run, rank = name.split("/")[:2]
                yield run,6+int(rank[-1]),name,actual,item
            del item
    audit.need(seen == expected.keys(), "missing files", expected.keys()-seen)


def process(run, d, path, digest, data, output):
    # audit.process uses the arm label only to enforce 3 copy-backs for J on device 6.
    # Restore the exact run ID before combining arms. No task or connection ID is remapped.
    role = {"db":"residue_db", "dj":"residue_dj", "d2j":"residue_dj", "d2b":"residue_db"}[run]
    local = defaultdict(list)
    result = audit.process(role, d, path, digest, data, local)
    for table,rows in local.items():
        for row in rows:
            audit.need(row["sample"] == role, "mislabeled record", row)
            row["sample"] = run
            output[table].append(row)
    return result


def save(args, name, payload):
    dst = args.out/name
    if args.check:
        audit.need(dst.read_bytes() == payload, "replay differs", dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refs", type=Path, default=BASE/"refs")
    p.add_argument("--preview", type=Path, default=BASE/"preview.tgz")
    p.add_argument("--reverse", type=Path, default=BASE/"reverse.tgz")
    p.add_argument("--reverse-sha256", help="optional externally verified SHA-256 of reverse_inputs.sha256")
    p.add_argument("--out", type=Path, default=HERE/"four")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    inputs = [(args.preview, "traces.sha256", ("db","dj"), audit.SOURCES[0][-1]),
              (args.reverse, "reverse_inputs.sha256", ("d2j","d2b"), args.reverse_sha256)]
    allrows, records, errors = defaultdict(list), {}, []
    for path, manifest, runs, lock in inputs:
        for run,device,name,h,raw in source(path,args.refs/manifest,allrows["inputs"],runs,lock):
            records[run,device] = process(run,device,name,h,raw,allrows)
            del raw
            print(run,device,"verified",flush=True)
    audit.need(len(records) == 8, "missing rank or arm")
    # Always score in the B to J direction, irrespective of the acquisition order.
    pairs = [("db","dj"),("d2b","d2j"),("db","d2b"),("dj","d2j"),("db","d2j"),("d2b","dj")]
    for left,right in pairs:
        for d in (6,7):
            a,b = [records[r,d][0] for r in (left,right)]
            raw_views = {k:a[k] == b[k] for k in a}
            try:
                audit.compare(left,right,d,records,allrows)
            except ValueError as exc:
                errors.append(dict(control=left,comparison=right,device=d,comparison_views=raw_views,
                                   why=str(exc)))
    pairs = allrows["comparison"][:4]
    for pair in pairs:
        print(pair["control"],pair["comparison"],pair["device"],"raw delta",pair["raw_delta"],
              "destroy delta",pair["destroy_delta"],"same after copy alone",pair["same_no_copy"])
    summary = dict(orders=[["db","dj"],["d2j","d2b"]], audit_sha256=AUDIT_HASH,
                   checked_ranks=len(records), comparisons=len(allrows["comparison"]),
                   errors=errors, cleanup_diagnostic_ok=not errors,
                   original_gate_modified=False)
    for name,rows in allrows.items():
        if not rows:
            continue
        buf = io.StringIO()
        w = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        save(args, name+".csv", buf.getvalue().encode("utf-8"))
    payload = json.dumps(summary, indent=2, allow_nan=False)+"\n"
    save(args, "audit.json", payload.encode("utf-8"))
    print(payload)
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
