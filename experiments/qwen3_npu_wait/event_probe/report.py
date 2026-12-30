"""Run in the experiment root or the unpacked evidence directory."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

MODES = {"audit": (2, 3), "short": (4, 10)}


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_log(name):
    text = Path(name + ".log").read_text(encoding="utf8", errors="replace")
    check(Path(name + ".exit").read_text().strip() == "0", "failed run")
    mode, = re.findall(r"^variant eventprobe 00000 mode (audit|short)\s*$", text, re.M)
    warm, measured = MODES[mode]
    rows = []
    for m in re.finditer(r"Q67_SYNC ((?:-?\d+ ){13}-?\d+)(?!\d)", text):
        rank, tid, mark, hits, rc, failed, *stamps = map(int, m[1].split())
        check(rank in (0, 1) and tid > 0 and hits == 1 and rc == failed == 0, m[0])
        check(1 <= mark <= (warm + measured) * 28, m[0])
        step = (mark - 1) // 28 + 1
        row = dict(run=name, rank=rank, device=6+rank, tid=tid, step=step,
                   warmup=int(step <= warm), mark=mark, frame=(mark-1) % 28 + 1,
                   start_mono_ns=stamps[0], acl_start_mono_ns=stamps[1],
                   acl_end_mono_ns=stamps[2], end_mono_ns=stamps[3])
        for clock, ts in (("wall", stamps[:4]), ("cpu", stamps[4:])):
            check(ts == sorted(ts), m[0])
            for key, a, b in zip(("pre", "acl", "post"), ts, ts[1:]):
                row[key + "_" + clock + "_ns"] = b-a
        rows.append(row)
    check(len(rows) == text.count("Q67_SYNC ") > 0, "missing or truncated diagnostic records")
    rows.sort(key=lambda r: (r["rank"], r["mark"]))
    summaries = [json.loads(s) for s in re.findall(r"NPU_CKPT_SIDE (\{[^{}]+\})", text)]
    for rank in (0, 1):
        group = [r for r in rows if r["rank"] == rank]
        check(len({r["tid"] for r in group}) == 1 and
              len({r["mark"] for r in group}) == len(group), (rank, "TLS coverage"))
        check({r["step"] for r in group} == set(range(1, warm + measured + 1)),
              (rank, "no waits observed for one or more steps"))
        if mode == "audit":
            audit, = [s for s in summaries if int(s["rank"]) == rank]
            check(audit["bound_mark"] == 28*(warm+measured) and audit["bound_wait"] == len(group)
                  and audit.get("bound_ready", 0) + len(group) == audit["bound_mark"] - 1,
                  (rank, "audit counters", audit))
    return rows


def summarize(rows):
    for rank, step in sorted({(r["rank"], r["step"]) for r in rows}):
        group = [r for r in rows if r["rank"] == rank and r["step"] == step]
        first = group[0]
        out = {k: first[k] for k in ("run", "rank", "device", "tid", "step", "warmup")}
        out.update(waits=len(group), pre_ge1ms=sum(r["pre_wall_ns"] >= 1_000_000 for r in group))
        for part in ("pre", "acl", "post"):
            for clock in ("wall", "cpu"):
                col = part + "_" + clock
                out[col + "_ms"] = sum(r[col + "_ns"] for r in group) / 1e6
        out["pre_max_ms"] = max(r["pre_wall_ns"] for r in group) / 1e6
        out["pre_cpu_pct"] = round(100 * out["pre_cpu_ms"] / out["pre_wall_ms"], 4)
        yield out


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for name in args.runs:
        calls = read_log(name)
        steps = list(summarize(calls))
        if not args.check_only:
            write(Path(name + "_sync_calls.csv"), calls)
            write(Path(name + "_sync_steps.csv"), steps)
        for rank in (0, 1):
            active = [r for r in steps if r["rank"] == rank and not r["warmup"]]
            keys = ("waits", "pre_ge1ms", "pre_wall_ms", "pre_cpu_ms", "pre_cpu_pct",
                    "acl_wall_ms", "acl_cpu_ms", "post_wall_ms")
            print(name, rank + 6, "median over measured steps",
                  {k: round(median(r[k] for r in active), 5) for k in keys})
