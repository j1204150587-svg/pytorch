"""Offline upper envelope of an earlier source fence, from unchanged B/P Level2.
No rule discovered here is an online eligibility test. All times are integer ns.
"""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import io
from pathlib import Path
import statistics
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "Qwen3-MoE-Infra67-private"
L2 = ROOT / "l2" / "replay"
if not __debug__:
    raise ValueError("Run with assertions enabled")
for path, pin in [
    (ROOT / "l2/ingest.py", "fe85d86cffe74c733d82ec25064752b16287c23bc685dbdda65b88fd1c3c6d43"),
    (L2 / "links.csv", "27e6f3c6ba1f7366c2c668418fffd5ef7b318a49c82c0a57c8d476b689626902"),
    (L2 / "frames.csv", "ef88383a680470de1a3b786f4d422009f43b731552d9df5700d21ce16a869cb2"),
    (L2 / "steps.csv", "568606e95d46e26c86ebf2d87f6270aa199fc2e268374a14ae37979263e31555"),
    (ROOT / "overlay/checkpoint_scratch.py", "ee8d4c2cbfb9091e30d9a3e8e940ff47385378c8a41216bc9997dca2cbbe8c4d"),
    (HERE.parent / "Qwen3-MoE-Infra67-kunpeng/evidence/workload/experts.py", "19ed2638bab27e6412bae28ed435214d93cb6fe4a1dd957359078b90eef4a754"),
    (HERE.parent / "Qwen3-MoE-Infra67-scratch/l2/replay/contributions.csv", "e4126473e9e1599c32cead8628e8cc8471886851c0e08be1bb2233d42d2ba18f"),
]:
    got = sha256(path.read_bytes()).hexdigest()
    assert got == pin, (path, got)
sys.path.insert(0, str(ROOT / "l2"))
from ingest import Trace, sources, one

pins = SimpleNamespace(
    archive=ROOT / "preview.tgz", manifest=ROOT / "refs/traces.sha256", self_test=False,
    archive_sha256="dc71b6b88a35e653d45d1b2f2b767ddb565a5156f836d0186d9b3f34f9c4bda0",
    manifest_sha256="1c8107d09996d635f12fd8ccde6cd68ff4dc99f9f9440b9db43b2b6b5de5e7e4")


def read(name):
    with (L2/name).open("r", encoding="utf-8", newline="") as fd:
        return list(csv.DictReader(fd))


def key(x):
    return x["run"], int(x["device"]), int(x["step"]), int(x["frame"])


def dump(name, rows, check):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = stream.getvalue().encode()
    if check:
        assert (HERE/name).read_bytes() == raw, name
    else:
        with (HERE/name).open("xb") as fd:
            fd.write(raw)
    return f"{sha256(raw).hexdigest()}  {name}\n"


def replay():
    anchors = defaultdict(dict)
    for row in read("links.csv"):
        group = anchors[key(row)]
        assert row["role"] not in group
        group[row["role"]] = row
    assert len(anchors) == 672
    base = {key(x): x for x in read("frames.csv")}
    output = []
    for run, device, raw, _ in sources(pins, defaultdict(list)):
        print(run, device, flush=True)
        t = Trace(raw["trace_view.json"])
        groups = t.kernels(raw["kernel_details.csv"], device)
        for step, group in groups.items():
            main = sorted(e for e in group if e.sid == 47)
            idx = {e.a: j for j, e in enumerate(main)}
            for frame in range(28):
                address = (run, device, step, frame)
                links = anchors.pop(address)
                assert len(links) == 19
                i = idx[int(links["sort"]["start_ns"])]
                desc = ("Cast", "Cast", "Sort", "Cast", "ZerosLike", "Fill", "LinearIndex",
                        "ScatterElementsV2", "FloorDiv", "GatherV3", "MemSet", "Cumsum")
                seq = main[i-3:i+9]
                assert tuple(group[e][1] for e in seq) == desc
                score, cast, sort, post, zero, fill, linear, primary, div, gather, reset, cumsum = seq
                for role, event in zip(("sort", "zero", "fill", "linear", "primary", "div", "gather1", "memset", "cumsum"), seq[3:]):
                    row = links[role]
                    assert int(row["start_ns"]) == event.a and int(row["end_ns"]) == event.b
                    assert int(row["task"]) == event.task and int(row["cid"]) == t.parents[event.key]
                assert [group[e][3] for e in (sort, post, zero, fill, linear, primary, div, gather)] == [
                    "40", "40", "1", "40", "40", "1", "40", "40"]
                eq = [t.link(e)[0] for e in seq]
                assert eq[2] == eq[3] and eq[6] == eq[7]
                assert all(a.b <= b.a + 1 for a,b in zip(seq,seq[1:]))
                assert all(a == b or a.b <= b.a for a,b in zip(eq,eq[1:]))
                assert len({e.sid for e in eq}) == 1
                disp = base.pop(address)
                inverse = links["inverse"]
                rng = links["range"]
                assert int(disp["inverse_start_ns"]) == int(inverse["start_ns"])
                # If the side lane is shared, inverse can start after the floating write.
                # For an intentionally pessimistic check, start Range only after primary.
                tail_room = int(disp["gmm2_end_ns"]) - primary.b - (int(inverse["end_ns"])-int(rng["start_ns"]))
                origin = sort.dt + post.dt + div.dt + gather.dt
                side = zero.dt + fill.dt + linear.dt + primary.dt
                assert origin < side
                release = cast.b
                # Account for actual queue service already finished by the anchor.
                lead = min(release-t.link(e)[1].b for e in (sort,post,zero,fill,linear,primary,div,gather))
                assert lead > 0 and tail_room > 0
                gap = gather.b - sort.a - origin - side
                assert gap >= 0
                row = dict(run=run,device=device,step=step,frame=frame,stream=47,
                    trigger_task=cast.task,sort_task=sort.task,sort_cid=eq[2].key,sort_connection=sort.key,
                    sort_release_ns=release,sort_start_ns=sort.a,sort_end_ns=post.b,primary_task=primary.task,
                    primary_cid=eq[7].key,primary_connection=primary.key,primary_start_ns=primary.a,
                    primary_end_ns=primary.b,first_gather_end_ns=gather.b,
                    sort_ns=sort.dt+post.dt,sort_core_ns=sort.dt,zero_ns=zero.dt,
                    fill_ns=fill.dt,linear_ns=linear.dt,primary_ns=primary.dt,
                    collect_ns=div.dt+gather.dt,side_ns=side,origin_ns=origin,
                    uncovered_ns=gap,window_ns=cumsum.b-sort.a,
                    start_lead_ns=lead,tail_room_ns=tail_room,
                    enqueue_span_ns=eq[9].a-eq[2].b,hidden_queue_span_ns=eq[9].a-eq[2].b if lead>0 else 0,
                    first_free_ns=round(float(disp["first_free_us"])*1e3),
                    producer_span_ns=round(float(disp["host_sort_to_gather2_us"])*1e3))
                output.append(row)
        del t, groups
    assert len(output) == 672 and not anchors and not base
    return sorted(output,key=key)


def summarize(rows):
    step_rows, summary_rows, comparisons = [], [], []
    keys = ["sort", "sort_core", "zero", "fill", "linear", "primary", "collect", "side", "origin",
            "uncovered", "window", "enqueue_span", "first_free", "producer_span"]
    for run in ("db", "dp", "d2p", "d2b"):
        for device in (6,7):
            group = [r for r in rows if r["run"] == run and r["device"] == device]
            assert len(group) == 84
            for step in (4,5,6,None):
                frames = [r for r in group if not step or r["step"] == step]
                assert len(frames) == (28 if step else 84)
                item = dict(run=run,device=device)
                if step:
                    item["step"] = step
                each = len(frames)//28
                item.update({k+"_ms": round(sum(x[k+"_ns"] for x in frames)/(1e6*each),6) for k in keys})
                item["min_lead_ms"] = min(r["start_lead_ns"] for r in frames)/1e6
                item["min_tail_ms"] = min(r["tail_room_ns"] for r in frames)/1e6
                item["min_envelope_us"] = min(r["origin_ns"] for r in frames)/1e3
                item["allowance_ms"] = round(item["origin_ms"] - 7.6,6)
                item["allowance_per_frame_us"] = round(item["allowance_ms"]*1e3/28,6)
                item["fraction_needed"] = round(7.6/item["origin_ms"],6)
                (step_rows if step else summary_rows).append(item)
    for arm,b,p in (("BP","db","dp"),("PB","d2b","d2p")):
        for d in (6,7):
            x,y = [one(r for r in summary_rows if r["run"] == label and r["device"] == d) for label in (b,p)]
            comparisons.append(dict(order=arm,device=d,**{k+"_ms": round(y[k+"_ms"]-x[k+"_ms"],6) for k in keys}))
    return step_rows,summary_rows,comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frames = replay()
    steps, summary, deltas = summarize(frames)
    outputs = ("frames.csv","steps.csv","summary.csv","deltas.csv")
    table = "".join(dump(name,rows,args.check) for name,rows in zip(outputs,(frames,steps,summary,deltas)))
    if args.check:
        assert (HERE/"results.sha256").read_bytes() == table.encode()
    else:
        with (HERE/"results.sha256").open("xb") as fh:
            fh.write(table.encode())
    print("PREFIX_WINDOW_OK", len(frames), len(steps), len(summary), len(deltas))


if __name__ == "__main__":
    main()
