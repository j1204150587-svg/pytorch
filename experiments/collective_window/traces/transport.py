"""Audit both sides of each HCCL AllGather chunk from paired raw Level2 traces."""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import statistics as st
import tarfile

HERE = Path(__file__).resolve().parent
HISTORY = {"pacing": ["da", "dv"], "burst": ["da", "dv"], "mixed": ["da", "dd"]}
RANKS = ("rank000", "rank001")
STEPS = (4, 5, 6)
ELEMENTS = 1_504_745_640
BYTES = 2 * ELEMENTS
CHUNK = 100 * 1024**2
N = (BYTES + CHUNK - 1) // CHUNK


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def start(x):
    return int(Decimal(str(x["ts"])) * 1000)


def duration(x):
    return round(x["dur"] * 1000)


def end(x):
    return start(x) + duration(x)


def overlap(x, y):
    return max(0, min(end(x), end(y)) - max(start(x), start(y)))


def sources(root, archive, runs):
    if archive:
        targets = {(r, rank) for r in runs for rank in RANKS}
        with tarfile.open(archive, "r|gz") as tar:
            for f in tar:
                p = f.name.removeprefix("./")
                parts = p.split("/")
                if f.isfile() and tuple(parts[:2]) in targets and parts[-1] == "trace_view.json":
                    yield p, tar.extractfile(f).read()
    else:
        for r in runs:
            for rank in RANKS:
                for path in (root / r / rank).rglob("trace_view.json"):
                    yield path.relative_to(root).as_posix(), path.read_bytes()


def parse(raw, rank, key):
    tree = json.loads(raw)
    if isinstance(tree, dict):
        tree = tree["traceEvents"]
    ids = {x["args"]["name"]: x["pid"] for x in tree if x.get("name") == "process_name"}
    events = [x for x in tree if x.get("ph") == "X"]
    comm = sorted([x for x in events if x["pid"] == ids["Communication"]], key=start)
    calls = [x for x in comm if x["name"].startswith("hcom_allGather") and x["args"]["count"] == ELEMENTS]
    steps = sorted(int(x["name"].split("#")[1])+1 for x in events if x["name"].startswith("ProfilerStep#"))
    check(steps == list(STEPS) and len(calls) == 3, (key, "window", steps, len(calls)))
    for name in ("c10d::_allgather_base_", "HcclAllgatherBase", "Dequeue@HcclAllGather"):
        check(sum(x["name"] == name for x in events) == len(calls), (key, "unexpected host path", name))
    exposed = [x for x in events if x["pid"] == ids["Overlap Analysis"]
               and x["name"] == "Communication(Not Overlapped)"]
    hw = [x for x in events if x["pid"] == ids["Ascend Hardware"]]
    conns = {x["args"]["connection_id"] for x in calls}
    lookup = {}
    for h in hw:
        u = h["args"]
        if u.get("connection_id") in conns:
            index = (u["connection_id"], h["tid"], u["Task Id"])
            check(index not in lookup, (key, "duplicate device index", index))
            lookup[index] = h
    results = {}
    for step, c in zip(STEPS, calls):
        info = c["args"]
        cn = info["connection_id"]
        check((info["rank_size"], info["data_type"], info["alg_type"]) == (2, "BFP16", "RING-RING-NHR"),
              (key, step, "communication parameters", info))
        # Some local notifications have zero recorded duration. Keep their
        # time points for the handshake order even when their intersection is 0.
        a, b = start(c), end(c)
        items = [x for x in comm if "stream id" in x["args"] and start(x) < b and end(x) > a]
        details = dict(**key, rank=rank, step=step, collective=c["name"], connection_id=cn,
                       algorithm=info["alg_type"], count=info["count"], dtype=info["data_type"],
                       start_ns=start(c), end_ns=end(c), span_ms=duration(c)/1e6,
                       exposed_ms=sum(overlap(c, x) for x in exposed)/1e6)
        waits = [x for x in hw if x["name"] == "EVENT_WAIT" and overlap(x, c) > duration(c)*0.99]
        details.update(blocking_streams=" ".join(str(x["tid"]) for x in waits),
                       blocking_ms=max((overlap(x, c) for x in waits), default=0)/1e6)
        for x in items:
            u = x["args"]
            index = (cn, u["stream id"], u["task id"])
            h = lookup.get(index)
            check(h and abs(start(h)-start(x)) <= 1 and abs(end(h)-end(x)) <= 1,
                  (key, step, "hardware time mismatch", index))
            if x["name"] == "Memcpy":
                check(h["name"] == "MEMCPY_ASYNC" and h["args"]["size(B)"] == u["size(Byte)"]
                      and u["transport type"] == "SDMA", (key, step, "not matching SDMA", index))
            if x["name"] in ("Notify_Record", "Notify_Wait"):
                check(h["name"] == x["name"].upper(), (key, step, "notify mismatch", index))
        copies = [x for x in items if x["name"] == "Memcpy"]
        details["copies"] = len(copies)
        totals = defaultdict(int)
        for x in copies:
            totals[x["args"]["link type"]] += duration(x)
        details.update(on_chip_sum_ms=totals["ON_CHIP"]/1e6, sio_sum_ms=totals["SIO"]/1e6)
        chunks = []
        try:
            check(len(copies) == 3*N, ("unexpected copy count", len(copies)))
            for j in range(N):
                local, link, sub = triple = copies[3*j:3*j+3]
                buf = [x["args"] for x in triple]
                check([d["src rank"] for d in buf] == [rank]*3
                      and [d["dst rank"] for d in buf] == [rank, 1-rank, rank]
                      and [d["link type"] for d in buf] == ["ON_CHIP", "SIO", "ON_CHIP"],
                      ("changed transfer order or direction", j))
                check(all(d["size(Byte)"] == min(CHUNK, BYTES-j*CHUNK) for d in buf),
                      ("changed chunk sizes", j))
                stream = buf[0]["stream id"]
                check(stream == buf[1]["stream id"] != buf[2]["stream id"], ("stream change", j))
                between = [x for x in items if x["args"]["stream id"] == stream
                           and start(local) < start(x) < start(link)]
                check(len(between) >= 3, ("missing handshake", j))
                rec, wait = between[1:3]
                check((rec["name"], wait["name"]) == ("Notify_Record", "Notify_Wait")
                      and all(x["args"]["src rank"] == rank and x["args"]["dst rank"] == 1-rank
                              for x in (rec, wait)), ("handshake", j))
                check(end(local) <= start(rec) + 1 and end(rec) <= start(wait) + 1
                      and end(wait) <= start(link) + 1, ("local order", j))
                chunks.append(dict(local=local, link=link, sub=sub, rec=rec, wait=wait))
        except ValueError as err:
            details["mismatch"] = str(err)
            chunks.clear()
        else:
            details["mismatch"] = ""
        results[step] = details, chunks
    return results


def pair(key, a, b, index):
    x, y = a[1][index], b[1][index]
    row = dict(**key, step=a[0]["step"], chunk=index+1, size_bytes=x["local"]["args"]["size(Byte)"])
    for rank, d, other, group in ((0, x, y, a), (1, y, x, b)):
        rec = d["rec"]["args"]["notify_id"]
        check(rec == other["wait"]["args"]["notify_id"], (key, index, "peer notify ID", rec))
        row[f"connection{rank}"] = group[0]["connection_id"]
        row[f"notify{rank}_to_{1-rank}"] = rec
        row[f"main_stream{rank}"] = d["local"]["args"]["stream id"]
        row[f"aux_stream{rank}"] = d["sub"]["args"]["stream id"]
        for field, event in d.items():
            k = field + str(rank)
            row[k+"_task"] = event["args"]["task id"]
            row[k+"_ns"] = start(event)
            row[k+"_us"] = duration(event) / 1000
        row[f"link_sub_overlap{rank}_us"] = overlap(d["link"], d["sub"])/1000
    # No clock subtraction across ranks for same_rank_residual_us. The other
    # quantities here use the nominal device timestamps and can include skew.
    row.update(local_start_delta_us=(start(y["local"])-start(x["local"]))/1000,
               notify_lag_us=(end(x["wait"])-end(y["rec"]))/1000,
               overlap_us=overlap(x["wait"], y["local"])/1000,
               residual_us=(duration(x["wait"])-overlap(x["wait"], y["local"]))/1000,
               same_rank_residual_us=(duration(x["wait"])-duration(y["local"])+duration(x["local"]))/1000)
    return row


def study(label, root, archive, manifest, runs, tables):
    expected = {} if not manifest else {p: h for h, p in (
        s.split("  ", 1) for s in manifest.read_text(encoding="utf8").splitlines() if s.strip())}
    data = {}
    for path, raw in sources(root, archive, runs):
        run, name = path.split("/")[:2]
        rank = RANKS.index(name)
        digest = hashlib.sha256(raw).hexdigest()
        check(not manifest or expected.get(path) == digest, ("SHA256 mismatch", path))
        check((run, rank) not in data, ("duplicate", path))
        key = dict(study=label, run=run)
        tables["inputs"].append(dict(**key, rank=rank, path=path, sha256=digest, verified=bool(manifest)))
        data[run, rank] = parse(raw, rank, key)
        print("Read", label, run, name, digest, flush=True)
    check(len(data) == len(runs)*2, ("incomplete run", label, sorted(data)))
    for run in runs:
        for step in STEPS:
            a, b = (data[run, r][step] for r in (0, 1))
            tables["collectives"].extend([a[0], b[0]])
            if a[0]["mismatch"] or b[0]["mismatch"]:
                continue
            key = dict(study=label, run=run)
            rows = [pair(key, a, b, j) for j in range(N)]
            tables["dma_pairs"].extend(rows)
            totals = {k[:-3]+"_ms": round(sum(x[k] for x in rows)/1000, 6)
                      for k in rows[0] if k.endswith("_us")}
            tables["steps"].append(dict(**key, step=step, chunks=N, **totals))


def summarize(tables):
    for scope, rows, unit in (("step", tables["steps"], "_ms"),
                              ("middle", [r for r in tables["dma_pairs"] if 1 < r["chunk"] < N], "_us")):
        if not rows:
            continue
        for k in rows[0]:
            if k.endswith(unit):
                values = [x[k] for x in rows]
                tables["summary"].append(dict(scope=scope, metric=k, samples=len(rows), minimum=min(values),
                                               median=round(st.median(values), 6), mean=round(st.mean(values), 6),
                                               maximum=max(values)))
    if tables["steps"]:
        total = sum(s["wait0_ms"] for s in tables["steps"])
        covered = sum(s["overlap_ms"] for s in tables["steps"])
        print("Matched pairs", len(tables["dma_pairs"]), "coverage_pct", 100*covered/total if total else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", help="Level2 run directories. Omit for the three historical archives.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--label", default="new")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tables = {k: [] for k in ("inputs", "collectives", "dma_pairs", "steps", "summary")}
    if args.runs:
        check(args.out and args.out.resolve() != HERE, "use a separate --out for new traces")
        study(args.label, args.root, args.archive, args.manifest, args.runs, tables)
    else:
        check(not args.archive and not args.manifest, "supply --runs for new traces")
        for name, runs in HISTORY.items():
            base = HERE.parents[1] / ("Qwen3-MoE-Infra67-" + name)
            study(name, base, base/"traces.tgz", base/"evidence/traces.sha256", runs, tables)
    summarize(tables)
    out = args.out or HERE
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (out/(name+".csv")).open("w", encoding="utf8", newline="") as f:
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    check(len(tables["steps"])*2 == len(tables["collectives"]),
          "DMA layout changed. See collectives.csv mismatch column. Do not extrapolate missing pairs.")


if __name__ == "__main__":
    main()
