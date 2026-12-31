"""Replay repaired S only. No dependency on the candidate or model imports."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent / "Qwen3-MoE-Infra67-epoch/bs_l2"
MANIFEST = "94ece89c60c9d22388e5c27ba61426d1097cd47f8f8038e992a91143bdcc8d96"
FRAMES = "a9a54ecdba3be2e998ad590388f55e3a5faa52258d4689c04f422ea4f218a9a5"
ARCHIVE = "4fdc96f3529b086c8603325f990f70a6dc0f03cff0bd278be009cd240fb332d1"
# Exact serialization of this pinned trace, not an arbitrary JSON parser.
RX = re.compile(rb'\{"ph": "X", "name": "([^"]+)", "pid": (\d+), "tid": (\d+), '
                rb'"ts": "(\d+)\.(\d{3})", "dur": ([.0-9]+), "cat": "cpu_op"')
TAIL = ["aten::index_select", "aten::view", "aten::unsqueeze", "aten::mul",
        "aten::sum", "aten::view", "aten::add"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main_thread(blob):
    from decimal import Decimal
    events = []
    for m in RX.finditer(blob):
        raw, pid, tid, t, frac, dur = m.groups()
        if pid != tid:
            continue
        start = int(t) * 1000 + int(frac)
        events.append((start, start + round(Decimal(dur.decode()) * 1000), raw.decode()))
    events.sort(key=lambda x: (x[0], -x[1]))
    modes, stack = [], []
    for i, (start, end, name) in enumerate(events):
        while stack and stack[-1][1] <= start:
            stack.pop()
        if name == "PythonDispatchMode":
            require(stack and stack[-1][1] >= end, "mode lacks parent")
            outer = stack[-1][2]
            inner = []
            j = i + 1
            while j < len(events) and events[j][0] < end:
                a, b, n = events[j]
                if n == outer and b <= end:
                    inner.append(b - a)
                j += 1
            require(len(inner) == 1 and inner[0] <= end - start, ("inner", outer, inner))
            modes.append((start, end, outer, inner[0]))
        stack.append((start, end, name))
    require(len(modes) == 31 * 84, ("visible mode count", len(modes)))
    return modes


def report(path, rows, check):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = buf.getvalue().encode()
    if check or path.exists():
        require(path.read_bytes() == raw, path)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    print(sha256(raw).hexdigest(), path.name)


def run(root, check):
    manifest = (root / "inputs.sha256").read_bytes()
    frame_data = (root / "replay/frames.csv").read_bytes()
    require(sha256(manifest).hexdigest() == MANIFEST and sha256(frame_data).hexdigest() == FRAMES,
            "historical inputs changed")
    expected = {name: h for h, name in (s.split("  ", 1) for s in manifest.decode().splitlines())
                if name.startswith(("cds/", "cd2s/")) and name.endswith("trace_view.json")}
    require(len(expected) == 4, "missing S traces")
    archive = root / "preview.tgz"
    digest = sha256()
    with archive.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 ** 2), b""):
            digest.update(block)
    require(digest.hexdigest() == ARCHIVE, "archive mismatch")
    frames = list(csv.DictReader(io.StringIO(frame_data.decode())))
    detail, summary = [], []
    with tarfile.open(archive, "r|gz") as tf:
        for item in tf:
            if item.name not in expected:
                continue
            raw = tf.extractfile(item).read()
            require(sha256(raw).hexdigest() == expected.pop(item.name), item.name)
            modes = main_thread(raw)
            del raw
            run, rank = item.name.split("/")[:2]
            device = 6 + int(rank[-1])
            rows = [r for r in frames if r["run"] == run and int(r["device"]) == device]
            require([(int(r["step"]), int(r["frame"])) for r in rows] ==
                    [(s, f) for s in (4, 5, 6) for f in range(28)], "frame order")
            prefix = dict(run=run, device=device)
            for seq, row in enumerate(rows):
                chunk = modes[seq*31:(seq+1)*31]
                labels = [r[2] for r in chunk]
                require(labels.count("aten::index_select") == 2 and labels[-7:] == TAIL, labels)
                require(chunk[-7][0] < int(row["gather2_start_ns"]), "device already started")
                def outside(items):
                    return sum(b-a-n for a, b, _, n in items)
                detail.append(dict(**prefix, step=row["step"], frame=row["frame"],
                                   visible=len(chunk), mode_excl_ns=outside(chunk),
                                   tail_excl_ns=outside(chunk[-7:]), post_excl_ns=outside(chunk[-6:]),
                                   second_free_us=row["second_free_us"],
                                   gather2_lead_us=row["gather2_lead_us"]))
            selected = detail[-84:]
            def mean_ms(k):
                return round(sum(r[k] for r in selected)/3e6, 6)
            summary.append(dict(**prefix, frames=len(selected), visible_per_step=len(modes)//3,
                                tail_visible_per_step=28*len(TAIL),
                                mode_excl_ms=mean_ms("mode_excl_ns"),
                                tail_excl_ms=mean_ms("tail_excl_ns"),
                                post_excl_ms=mean_ms("post_excl_ns"),
                                second_free_ms=round(sum(float(r["second_free_us"])
                                                         for r in selected)/3000, 6),
                                gather2_min_lead_ms=min(float(r["gather2_lead_us"])
                                                        for r in selected)/1000))
    require(not expected and len(detail) == 336, "incomplete replay")
    report(ROOT / "budget/frames.csv", detail, check)
    report(ROOT / "budget/summary.csv", summary, check)
    print("BUDGET_REPLAY_OK historical repaired S only, 336 frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.source, args.check)
