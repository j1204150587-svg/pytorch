"""Recompute the segment-size distributions from the frozen capacity archive."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
from collections import Counter
from itertools import accumulate
from pathlib import Path


HERE = Path(__file__).resolve().parent
CAPACITY = HERE.parents[1] / "Qwen3-MoE-Infra67-capacity"
ARCHIVE = "4697f6f938fed1754bb83255095062b7255b1cb004de2c67b8d51f035ec9c813"
MANIFEST = "0ecf6c7fe1a3594aa2cfcf330fce3fb8780bbf2dddec1028ba8d686c86e4f50c"
REFERENCE = "d92ec81d89d6cc17449cfc08fae08bd2a26746c8b6192049f90b02865fb4cb35"
PART = 3_009_491_280
OUT = 2 * PART + 112 + 512


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_archive(path):
    package = path.read_bytes()
    require(digest(package) == ARCHIVE, f"unexpected archive SHA-256: {path}")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(package), mode="r:gz") as tar:
        for member in tar:
            require(member.isfile() and member.name not in files and member.size < 10 << 20, member.name)
            files[member.name] = tar.extractfile(member).read()
    manifest = files.pop("records.sha256")
    require(digest(manifest) == MANIFEST, "records.sha256")
    listed = [line.split("  ", 1) for line in manifest.decode().splitlines()]
    require(len(listed) == len(files) == 54, "inventory size")
    require({name: sha for sha, name in listed} == {k: digest(v) for k, v in files.items()}, "inventory")
    return files


def calls(files, run, rank):
    device = rank + 6
    for edge in ("before", "after"):
        lines = files[f"{run}.{edge}"].decode().splitlines()
        require(["3", str(rank), str(device), str(device), "Ascend910"] in
                [line.split() for line in lines], f"{run} device {device}")
    require(b"POLICY default default 0 6,7" in files[run + ".log"], f"{run} device order")
    rt = json.loads(files[f"{run}/rank00{rank}/runtime.json"])
    metrics = json.loads(files[f"{run}/rank00{rank}/metrics.json"])
    require(rt["rank"] == rank and rt["world_size"] == 2 and rt["warmup_steps"] == 4 and
            metrics["steps"] == 10 and metrics["global_steps"] == 14 and not metrics["skipped_steps"],
            f"{run} rank {rank} window")
    lines = files[f"{run}/capacity{rank}.jsonl"].splitlines()
    require(len(lines) == 14, f"{run} rank {rank} sample count")
    prior = 0
    for step, line in enumerate(lines, 1):
        call = json.loads(line)
        require(call["rank"] == rank and call["name"] == "all_gather_into_tensor" and
                call["dtype"] == "torch.bfloat16" and call["alias"] and call["input_bytes"] == PART and
                call["output_bytes"] == 2 * PART and call["slot_delta"] == rank * PART and
                call["src_mod"] == rank * 336 and call["dst_mod"] == 0, f"{run}/{rank}/{step} call")
        for edge in ("before", "after"):
            snap = call[edge]
            require(snap["device"] == rank and snap["default"] and snap["time_ns"] > prior and
                    {"segment_pool_id", "is_expandable"} <= set(snap["keys"]), f"{run}/{rank}/{step} {edge}")
            prior = snap["time_ns"]
            yield dict(run=run, rank=rank, device=device, step=step,
                       phase="warmup" if step <= rt["warmup_steps"] else "steady", edge=edge), snap


def intact_histogram(sizes):
    return "|".join(f"{n}x{size}" for size, n in Counter(sizes).items())


def snapshot(key, snap):
    segments = snap["segments"]
    require(len({s["segment"] for s in segments}) == len(segments), f"{key} duplicate segment")
    ordinary = [s for s in segments if s["expandable"] is False and s["owner"] == [0, 0]]
    row = dict(**key, physical_free=snap["free"], observed_segments=len(segments),
               excluded_segments=len(segments) - len(ordinary))
    for same, name in ((True, "same"), (False, "other")):
        group = [s for s in ordinary if s["same"] is same]
        require(all(sum(b[1] for b in s["blocks"]) <= s["total"] for s in group), f"{key} block sum")
        # The probe omits blocks smaller than 1 MiB. A single visible block is
        # considered intact only if its size accounts for the entire segment.
        whole = sorted((s["total"] for s in group if s["blocks"] == [[0, s["total"], "inactive"]]),
                       reverse=True)
        blocks = sorted((size for s in group for _, size, state in s["blocks"] if state == "inactive"),
                        reverse=True)
        require(len(blocks) >= 2 and whole, f"{key} {name} missing blocks")
        row[name + "_hist"] = intact_histogram(whole)
        row[name + "_count"] = len(whole)
        row[name + "_intact"] = sum(whole)
        row[name + "_largest_block"] = blocks[0]
        row[name + "_second_block"] = blocks[1]
        if same:
            require(whole[0] == blocks[0] >= OUT, f"{key} cannot reserve output")
            rest = whole[1:]
            row["output_need"] = OUT
            row["output_slack"] = whole[0] - OUT
            row["input_need"] = PART + 512 if key["rank"] else 0
            row["same_remaining_intact"] = sum(rest)
            # Arithmetic lower bound only. The ordinary allocator cannot
            # concatenate independent segments. Never count a new allocation.
            prefix = [0, *accumulate(rest)]
            n = next((i for i, total in enumerate(prefix) if total >= row["input_need"]), None)
            require(n is not None, f"{key} too few intact bytes")
            row["min_input_segments"] = n
            row["prior_prefix"] = prefix[n - 1] if n else ""
            row["enough_prefix"] = prefix[n]
    row["total_intact"] = row["same_intact"] + row["other_intact"]
    return row


def summarize(rows):
    summary = []
    for run in ("cap1", "cap2"):
        for rank in (0, 1):
            for phase in ("warmup", "steady"):
                group = [r for r in rows if r["run"] == run and r["rank"] == rank and
                         r["phase"] == phase and r["edge"] == "before"]
                require(len(group) == (4 if phase == "warmup" else 10), "entry count")
                result = dict(run=run, device=rank + 6, phase=phase, calls=len(group))
                for k in ("physical_free", "same_intact", "other_intact", "total_intact"):
                    for fn in (min, max):
                        result[f"{k}_{fn.__name__}_GB"] = f"{fn(r[k] for r in group) / 1e9:.6f}"
                for k in ("same_largest_block", "same_second_block", "other_largest_block",
                          "excluded_segments", "min_input_segments"):
                    require(len({r[k] for r in group}) == 1, f"{run}/{rank}/{phase} varying {k}")
                    result[k] = group[0][k]
                summary.append(result)
    return summary


def compare_reference(rows, path):
    data = path.read_bytes()
    require(digest(data) == REFERENCE, f"unexpected reference SHA-256: {path}")
    ref = list(csv.DictReader(io.StringIO(data.decode())))
    require(len(ref) == 56, "capacity.csv length")
    for old, before, after in zip(ref, rows[::2], rows[1::2], strict=True):
        fields = dict(run=before["run"], device=before["device"], step=before["step"],
                      steady=int(before["phase"] == "steady"), input_need=before["input_need"],
                      output_need=before["output_need"], physical_free=before["physical_free"],
                      largest=before["same_largest_block"], second=before["same_second_block"],
                      after_largest=after["same_largest_block"], all_streams_intact_bytes=before["total_intact"])
        require(all(old[k] == str(v) for k, v in fields.items()), f"capacity.csv differs: {fields}")


def table(name, records, write):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    expected = buf.getvalue().encode()
    path = HERE / name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(expected)
    require(path.read_bytes() == expected, f"unexpected {name} rows")
    print(f"{name}  {len(records)} rows  {digest(expected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify archived samples and both CSVs, read only")
    mode.add_argument("--write", action="store_true", help="create missing CSVs and verify both")
    parser.add_argument("--archive", type=Path, default=CAPACITY / "records.tgz")
    parser.add_argument("--reference", type=Path, help="also compare 56 rows against the original capacity.csv")
    args = parser.parse_args()
    files = read_archive(args.archive)
    rows = [snapshot(key, snap) for run in ("cap1", "cap2") for rank in (0, 1)
            for key, snap in calls(files, run, rank)]
    require(len(rows) == 112 and all(r["excluded_segments"] == 0 for r in rows), "snapshot coverage")
    summary = summarize(rows)
    if args.reference:
        compare_reference(rows, args.reference)
        print("capacity.csv  56 matched calls")
    table("snapshots.csv", rows, args.write)
    table("summary.csv", summary, args.write)
    print("FRAGMENT_OK  54 archive files, 56 calls, 112 snapshots")


if __name__ == "__main__":
    main()
