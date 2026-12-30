"""Summarize active TorchNPU profiler steps without loading the full JSON trace.

Run in the experiment directory: python3 trace_stats.py pzero pall pd pds
Times in trace_view.json are microseconds. Inclusion uses start timestamps in
[ProfilerStep start, end). Queue reports are process totals; embedding counters
include warmup. Neither counter is apportioned across profiler steps.
"""
import argparse
from array import array
from decimal import Decimal
import json
import math
from pathlib import Path
import re
import sys


MARKERS = (
    "NPU42GuardedD2D", "NPU44GuardedSourceD2D",
    "NPU42MatchedD2D", "NPU44MatchedSourceD2D",
    "Enqueue@aclnnInplaceCopy", "Enqueue@acl_memcpy_device_to_device",
    "aten::copy_", "aten::embedding", "aten::embedding_dense_backward",
)
COPY_ENQUEUES = tuple(k for k in MARKERS if k.startswith("Enqueue@"))
QUEUE = re.compile(r"PTA_QUEUE_PRODUCER_WAKE (device=[0-9]+(?: [a-z_]+=[0-9]+)+)")
STEP = re.compile(r"ProfilerStep#(\d+)")


def events(stream):
    """Decode one array member at a time, accepting [] and {"traceEvents": []}."""
    decoder = json.JSONDecoder(parse_float=Decimal)
    buf = ""
    pos = 0

    def more():
        nonlocal buf, pos
        chunk = stream.read(256 * 1024)
        if not chunk:
            raise ValueError("unexpected EOF in trace_view.json")
        buf = buf[pos:] + chunk
        pos = 0

    def peek():
        nonlocal pos
        while True:
            if pos == len(buf):
                more()
            if not buf[pos].isspace():
                return buf[pos]
            pos += 1

    def take(ch):
        nonlocal pos
        if peek() != ch:
            raise ValueError(f"expected {ch!r} in trace_view.json")
        pos += 1

    def read_value():
        nonlocal pos
        peek()
        while True:
            try:
                result, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if len(buf) - pos > 32 * 1024 * 1024:
                    raise ValueError("invalid or oversized JSON member")
                more()
                continue
            if end == len(buf):  # A numeric token can continue in the next chunk.
                more()
                continue
            pos = end
            return result

    wrapped = peek() == "{"
    if wrapped:
        take("{")
        while True:
            key = read_value()
            take(":")
            if key == "traceEvents":
                break
            read_value()
            take(",")
    take("[")
    if peek() != "]":
        while True:
            yield read_value()
            if peek() == "]":
                break
            take(",")
    take("]")
    if wrapped:
        while peek() == ",":
            take(",")
            read_value()
            take(":")
            read_value()
        take("}")
    if buf[pos:].strip() or any(chunk.strip() for chunk in iter(lambda: stream.read(65536), "")):
        raise ValueError("trailing content in trace_view.json")


def duration_stats(values):
    """Linear interpolation at (N-1)*q. Missing timings are null, not zeros."""
    values = sorted(values)
    n = len(values)

    def percentile(q):
        if not n:
            return None
        lo, part = divmod((n - 1) * q, 100)
        if not part:
            return values[lo]
        return values[lo] + (values[lo + 1] - values[lo]) * part / 100

    total = math.fsum(values)
    return dict(count=n, total_us=total, mean_us=total / n if n else None,
                p50_us=percentile(50), p95_us=percentile(95), p99_us=percentile(99),
                max_us=values[-1] if n else None)


def summarize_trace(stream):
    # TorchNPU may place all ProfilerStep records after the enclosed CPU events.
    # Keep only compact timestamps and durations until the windows are known.
    starts = {name: array("q") for name in MARKERS}
    enqueue_ts = array("q")
    enqueue_us = array("d")
    copy_us = {name: array("d") for name in COPY_ENQUEUES}
    windows = []
    for event in events(stream):
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        enqueue = name.startswith("Enqueue@")
        if name not in starts and not enqueue and not name.startswith("ProfilerStep#"):
            continue
        # Avoid float rounding of absolute timestamps near 10**15 microseconds.
        ts = int(Decimal(event["ts"]) * 1000)
        if name in starts:
            starts[name].append(ts)
        if enqueue:
            dur = float(event["dur"])
            if not math.isfinite(dur) or dur < 0:
                raise ValueError(f"invalid enqueue duration for {name}")
            enqueue_ts.append(ts)
            enqueue_us.append(dur)
            if name in copy_us:
                copy_us[name].append(dur)
        elif name.startswith("ProfilerStep#"):
            step = STEP.fullmatch(name)
            if not step:
                raise ValueError(f"unexpected step name {name!r}")
            windows.append((ts, ts + int(Decimal(event["dur"]) * 1000), step[1]))

    windows.sort()
    labels = [label for _, _, label in windows]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError(f"missing or repeated ProfilerStep markers: {labels}")
    for i, (begin, end, _) in enumerate(windows):
        if begin >= end or (i and begin < windows[i - 1][1]):
            raise ValueError("invalid or overlapping ProfilerStep windows")

    def stats(ranges):
        def inside(ts):
            return any(start <= ts < end for start, end, _ in ranges)
        return dict(
            trace_counts={k: sum(inside(t) for t in v) for k, v in starts.items()},
            enqueue=duration_stats(d for t, d in zip(enqueue_ts, enqueue_us) if inside(t)),
            copy_enqueue={name: duration_stats(d for t, d in zip(starts[name], durations) if inside(t))
                          for name, durations in copy_us.items()},
        )

    aggregate = stats(windows)
    per_step = {w[2]: stats([w]) for w in windows}
    if sum(v["enqueue"]["count"] for v in per_step.values()) != aggregate["enqueue"]["count"]:
        raise ValueError("inconsistent enqueue totals")
    return dict(trace_step_count=len(windows), by_step=per_step,
                enqueue_outside_steps=len(enqueue_ts) - aggregate["enqueue"]["count"], **aggregate)


def queue_reports(stream):
    result = []
    for line in stream:
        for match in QUEUE.finditer(line):
            row = dict(field.split("=") for field in match[1].split())
            if int(row.get("drained", "0")) > 0:
                result.append({key: int(value) for key, value in row.items()})
    return result


def summarize_run(path):
    ranks = {}
    for rank in ("rank000", "rank001"):
        folder = path / rank
        traces = list(folder.rglob("trace_view.json"))
        if len(traces) != 1:
            raise ValueError(f"{folder}: expected one trace_view.json, got {len(traces)}")
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8-sig"))
        with traces[0].open(encoding="utf-8-sig") as stream:
            stats = summarize_trace(stream)
        stats["embedding_rebase_counts"] = metrics.get("embedding_rebase_counts", {})
        if stats["trace_step_count"] != 3 or metrics.get("steps", 3) != 3:
            raise ValueError(f"{folder}: expected three measured steps")
        ranks[rank] = stats
    with path.with_name(path.name + ".log").open(encoding="utf-8", errors="replace") as stream:
        reports = queue_reports(stream)
    return dict(queue_reports=reports, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    names = parser.parse_args().runs
    if len(set(names)) != len(names):
        parser.error("duplicate run names")
    result = {name: summarize_run(Path(name)) for name in names}
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()
