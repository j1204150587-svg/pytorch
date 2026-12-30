"""Read paired Level2 archives in memory. Write only small tables under this directory."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
from pathlib import Path
import runpy
import sys
import tarfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parent
DEMAND = SCRATCH.with_name("Qwen3-MoE-Infra67-demand")
ORDER = ("db", "ds", "d2s", "d2b")
ARCHIVE = "dda78afb9d254d3a5bab86c284a0438808d121211b227745bef9f904b737fedc"
MANIFEST = "78e9222dbdc8091677402881069213dc45f871f331f67a93d52b16c41ac38fe6"
STEPS = "c6d09dfd37db0bdfd0aad5a03f20466e6c82d5506c47caeaf6113d757f9546da"
COMM = "51b1dd958a0c97ff063997fb74f44f0ce2c5755c5b110db95455fda935bd2c20"
METHOD = "663931f62c7fd028f427e46042648f6e1c5849d9b987e93eb2b005c7164c57c5"
GAP = "2762b8f04d7228af348038259fe02822420883ef13729ef827c2f88adab6c014"


def check(condition, *msg):
    if not condition:
        raise ValueError(*msg)


def verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    check(h.hexdigest() == expected, path, h.hexdigest())


def decode(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def csvbytes(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("utf8")


def h2d(rows, run, device, comm, out):
    """Time transfers separately. No training inputs or frame state are read."""
    for step in sorted(rows["steps"]):
        tag = run, device, step.key
        [inp] = [s for s in rows["markers"]
                 if s.name == "jagged_input_and_h2d" and step.a <= s.a < step.b]
        calls = sorted(s for s in rows["cpu"] if s.name == "aten::to"
                       and inp.a <= s.a < s.b <= inp.b and s.tid == inp.tid)[-7:]
        apis = sorted(s for s in rows["cann"] if s.name == "AscendCL@aclrtMemcpy"
                      and inp.a <= s.a < s.b <= inp.b and s.tid == inp.tid)
        sync = sorted(s for s in rows["cann"] if s.name == "AscendCL@aclrtSynchronizeStream"
                      and calls[0].a <= s.a < s.b <= calls[-1].b and s.tid == inp.tid)
        check(len(sync) == len(apis) == len(calls) == 7, tag, "transfer count")
        check(all(c.a <= s.a < s.b <= a.a < a.b <= c.b for c, s, a in zip(calls, sync, apis)),
              tag, "transfer nesting")
        check(all(a.b <= b.a for a, b in zip(calls, calls[1:])), tag, "overlapping calls")
        [coll] = [x for x in rows["comm"] if x.name.lower().startswith("hcom_alltoall__")
                  and inp.a <= x.a < step.b]
        [audit] = [x for x in comm if x["name"] == "hcom_alltoall" and int(x["step"]) == step.key]
        check(audit["dtype"] == "INT64" and audit["elements"] == "2"
              and int(audit["start_ns"]) == coll.a and int(audit["end_ns"]) == coll.b,
              tag, "metadata exchange")
        count = calls[-1].b - calls[0].a
        copied = sum(a.b - a.a for a in apis)
        waits = sum(s.b - s.a for s in sync)
        out["h2d"].append(dict(run=run, device=device, step=step.key,
                               input_start_ns=inp.a, input_end_ns=inp.b,
                               first_to_ns=calls[0].a, last_to_end_ns=calls[-1].b,
                               to_span_ms=count / 1e6, memcpy_ms=copied / 1e6, sync_ms=waits / 1e6,
                               other_ms=(count - copied - waits) / 1e6,
                               alltoall_ns=coll.a, alltoall_end_ns=coll.b,
                               alltoall_ms=(coll.b - coll.a) / 1e6, cid=int(audit["cid"])))


def analyze(d, g, run, dev, parts, refs, out):
    comm = [r for r in refs["comm"] if r["run"] == run and int(r["device"]) == dev]
    check(len(comm) == 19, run, dev, "communication inventory")

    def parse_once(data):
        rows, flows = g.parse(data)
        h2d(rows, run, dev, comm, out)
        return rows, flows

    # Reuse the original gap split unchanged. The wrapper makes a second
    # read-only observation of the decoded events without parsing the trace twice.
    reader = SimpleNamespace(**dict(vars(g), parse=parse_once))
    d.process(reader, "scratch", run, dev, parts["trace_view.json"],
              decode(parts["step_trace_time.csv"]), out)
    rows = out["steps"][-3:]
    for row in rows:
        ref = refs["steps"][run, dev, row["step"]]
        check(abs(float(ref["stage_ms"]) - row["stage_ms"]) <= .000001 and
              abs(float(ref["free_ms"]) - row["free_ms"]) <= .001,
              run, dev, row["step"], "independent stage or Free")
    [first] = [r for r in rows if r["step"] == 4]
    [edge] = [r for r in comm if r["name"] == "hcom_allReduce" and r["elements"] == "1"]
    check(edge["dtype"] == "FP32" and edge["step"] == "4" and edge["index"] == "0",
          run, dev, "boundary all-reduce")
    [gap] = [r for r in out["anchors"] if r["run"] == run and r["device"] == dev and
             r["step"] == 4 and str(r["cid"]) == edge["cid"] and r["task"] == "MEMCPY_ASYNC"]
    check(gap["end_ns"] <= first["input_start_ns"] and
          int(edge["end_ns"]) <= first["input_start_ns"] and gap["enqueue_name"] == edge["queue"],
          run, dev, "boundary timing")
    out["boundary"].append(dict(run=run, device=dev, step=4, cid=edge["cid"], api=gap["api"],
                                connection=gap["connection"], gap_start_ns=gap["start_ns"],
                                memcpy_start_ns=gap["end_ns"], gap_ms=gap["duration_us"] / 1000,
                                cann_in_gap_ms=gap["cann_call_us"] / 1000,
                                allreduce_start_ns=int(edge["start_ns"]), allreduce_end_ns=int(edge["end_ns"]),
                                input_start_ns=first["input_start_ns"], idle_ms=first["idle_ms"],
                                to_api_end_ms=first["to_api_end_ms"]))


def read_archive(root, demand, out):
    files = {"scratch/preview.tgz": ARCHIVE, "scratch/refs/traces.sha256": MANIFEST,
             "scratch/l2/replay/steps.csv": STEPS, "scratch/l2/replay/communication.csv": COMM,
             "demand/dispatch_budget/replay.py": METHOD, "demand/evidence/gap67.py": GAP}
    for key, expected in files.items():
        base, filename = key.split("/", 1)
        verify((root if base == "scratch" else demand) / filename, expected)
    d = SimpleNamespace(**runpy.run_path(str(demand / "dispatch_budget/replay.py")))
    g = d.helper(demand / "evidence", {"gap67.py": GAP})
    refs = dict(comm=decode((root / "l2/replay/communication.csv").read_bytes()),
                steps={(r["run"], int(r["device"]), int(r["step"])): r
                       for r in decode((root / "l2/replay/steps.csv").read_bytes())})
    hashes = d.inventory(root / "refs/traces.sha256", MANIFEST)
    check(len(hashes) == 24, "expected 24 archive members")
    pending = defaultdict(dict)
    required = {(r, rank, f) for r in ORDER for rank in ("rank000", "rank001")
                for f in ("step_trace_time.csv", "trace_view.json")}
    with tarfile.open(root / "preview.tgz", "r|gz", bufsize=1 << 20) as tf:
        for item in tf:
            name = item.name.removeprefix("./")
            check(item.isfile() and name in hashes, "unknown or duplicate member", name)
            expected = hashes.pop(name)
            p = name.split("/")
            run, rank, kind = key = p[0], p[1], p[-1]
            if kind == "kernel_details.csv":
                continue
            check(key in required, "unexpected member", key)
            required.remove(key)
            files["scratch/preview.tgz/" + name] = expected
            raw = d.verified(tf.extractfile(item).read(), expected, name)
            dev = int(rank[-1]) + 6
            pending[run, dev][kind] = raw
            del raw
            if len(pending[run, dev]) == 2:
                analyze(d, g, run, dev, pending.pop((run, dev)), refs, out)
                print("checked", run, dev, flush=True)
    check(not required and not pending and not hashes, "incomplete inputs")
    return files


def summarize(out):
    transfers = {(r["run"], r["step"], r["device"]): r for r in out["h2d"]}
    for run in ORDER:
        for step in (4, 5, 6):
            a, b = (transfers[run, step, k] for k in (6, 7))
            diff = {k.removesuffix("_ns") + "_ms": (a[k] - b[k]) / 1e6
                    for k in ("first_to_ns", "last_to_end_ns", "alltoall_ns", "alltoall_end_ns")}
            out["arrivals"].append(dict(run=run, step=step, **diff,
                                        same_late_rank=int(diff["first_to_ms"] * diff["alltoall_ms"] > 0)))
    for name, count in (("steps", 24), ("means", 8), ("boundary", 8), ("h2d", 24), ("arrivals", 12)):
        check(len(out[name]) == count, name, count)
    print("max Free error ns", max(abs(r["delta_free_ns"]) for r in out["steps"]))
    print("same late rank", sum(r["same_late_rank"] for r in out["arrivals"]), "/12")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--demand", type=Path, default=DEMAND)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = defaultdict(list)
    inputs = read_archive(args.scratch, args.demand, out)
    summarize(out)
    tables = {name + ".csv": csvbytes(rows) for name, rows in out.items()}
    tables["inputs.sha256"] = "".join(f"{sha}  {k}\n" for k, sha in sorted(inputs.items())).encode()
    tables["results.sha256"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                                       for name, data in sorted(tables.items())).encode()
    for name, data in tables.items():
        path = HERE / name
        if args.check:
            check(path.read_bytes().replace(b"\r\n", b"\n") == data, name)
        else:
            path.write_bytes(data)
    print("verified" if args.check else "wrote", len(tables), "files")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
