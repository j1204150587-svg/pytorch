"""Verify four paired inspect runs and recompute caller PMU. Stdlib only."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

ORDER = ("pb1", "pl1", "pl2", "pb2")
TRAIN = "dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc"
SOURCE = "31155344233ae77360a630bbeacf1b43cfa18f1923cf2103cd5b3142db39ec5c"
COLS = "wall mono cpu core voluntary involuntary size enabled running cycles inst front back l1i l1d end".split()
PMU = ("cycles", "inst", "front", "back", "l1i", "l1d")
MEASURES = ("cpu_us", "wall_us", *PMU, "ipc", "front_pct", "back_pct", "l1i_mpki", "l1d_mpki")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_bytes())


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        csvfile = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        csvfile.writeheader()
        csvfile.writerows(rows)


def check_monitor(path):
    # Same torchrun parent/worker rule as the frozen workload verifier.
    log = path.read_text(encoding="utf-8")
    seen = set(re.findall(r"Process id:\s*(\d+)", log))
    procs = re.findall(r"^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\S+)", log, re.M)
    parents = {pid for pid, _, cmd in procs if cmd in ("pt_elastic", "torchrun")}
    workers = {pid for pid, ppid, cmd in procs if ppid in parents and cmd.startswith("python")}
    check(len(seen) == 2 and seen <= workers and "sampling failed" not in log,
          f"{path}: missing or foreign device process")


def delta(item, tag):
    check(len(item["start"]) == len(item["stop"]) == len(COLS), tag + " counter format")
    a, b = (dict(zip(COLS, item[k])) for k in ("start", "stop"))
    check(a["size"] == b["size"] == 6 and a["wall"] <= a["end"] and b["wall"] <= b["end"],
          tag + " group read")
    d = {k: b[k] - a[k] for k in COLS}
    check(min(d[k] for k in ("mono", "cpu", "cycles", "inst", "running", "enabled")) > 0
          and min(d[k] for k in (*PMU, "voluntary", "involuntary")) >= 0, tag + " counter delta")
    fraction = d["running"] / d["enabled"]
    check(.995 <= fraction <= 1, tag + " PMU coverage")
    return dict(cpu_us=d["cpu"] / 1e3, wall_us=d["mono"] / 1e3,
                **{k: d[k] for k in PMU}, ipc=d["inst"] / d["cycles"],
                front_pct=100 * d["front"] / d["cycles"], back_pct=100 * d["back"] / d["cycles"],
                l1i_mpki=1000 * d["l1i"] / d["inst"], l1d_mpki=1000 * d["l1d"] / d["inst"],
                fraction=fraction, voluntary=d["voluntary"], involuntary=d["involuntary"],
                start_core=a["core"], stop_core=b["core"], changed_core=int(a["core"] != b["core"]),
                start_read_us=(a["end"] - a["wall"]) / 1e3, stop_read_us=(b["end"] - b["wall"]) / 1e3,
                start_mono_ns=a["mono"], stop_mono_ns=b["mono"])


def collect(root):
    rows = []
    reference = {}
    last_ends = {}
    prev_run_end = 0
    for run in ORDER:
        lookup = int(run[1] == "l")
        check((root / (run + ".exit")).read_text().strip() == "0", run + " exit")
        check_monitor(root / (run + ".devices"))
        log = (root / (run + ".log")).read_text(encoding="utf-8", errors="replace")
        check(re.search(r"variant \S+ 00000 mode inspect", log), run + " inspect switches")
        start, end = [], []
        for rank in (0, 1):
            directory = root / run / f"rank{rank:03d}"
            v, r, m, ds = (load(directory / (k + ".json")) for k in ("pmu", "runtime", "metrics", "deepspeed"))
            tag = f"{run}/rank{rank}"
            check(v["api"] == "torch.distributed.distributed_c10d.all_gather_into_tensor"
                  and v["columns"] == COLS and v["train_sha256"] == TRAIN and v["source_sha256"] == SOURCE,
                  tag + " source or counter schema")
            check(v["rank"] == r["rank"] == rank and v["device"] == rank + 6 and r["world_size"] == 2
                  and r["device"] == f"npu:{rank}" and v["lookup"] == lookup and v["tid"] > 0, tag + " mapping")
            check(v["warm"] == r["warmup_steps"] == 2 and m["steps"] == len(m["step_shapes"]) == 3
                  and len(v["steps"]) == m["global_steps"] == 5 and m["skipped_steps"] == 0
                  and not (m["profiled"] or r["profiled"] or r["audited_losses"] or r["audit_updates"])
                  and math.isfinite(m["last_loss"]), tag + " training window")
            check(r["encoder_layers"] == 28 and r["num_experts"] == 32 and r["top_k"] == 5
                  and r["encoder_trainable_parameters"] == 2995716096 and r["seed"] == 1234
                  and r["batch_size_per_rank"] == ds["train_micro_batch_size_per_gpu"] == 1024
                  and r["checkpoint_layers"] and ds["zero_optimization"]["stage"] == 1
                  and ds["bf16"]["enabled"] and ds["gradient_accumulation_steps"] == 1
                  and not ds["zero_optimization"]["overlap_comm"], tag + " model or optimizer")
            conf = v["config"]
            check(conf["TORCH_NPU_HCCL_STAGE_INPUT"] == conf["TORCH_NPU_CKPT_SIDE_STREAM"] == "1"
                  and conf["TORCH_NPU_HCCL_STAGE_OUTPUT"] in (None, "0")
                  and conf["TORCH_NPU_HCCL_STAGE_AUDIT"] == conf["TORCH_NPU_CKPT_SIDE_AUDIT"] == "0",
                  tag + " input staging / checkpoint / audit")
            check(len(r["libtorch_npu"]) == 1 and re.fullmatch("[a-f0-9]{64}", next(iter(r["libtorch_npu"].values())) or ""),
                  tag + " library hash")
            fixed = (r, ds, m["step_shapes"], conf, v["firstlineno"])
            check(reference.setdefault(rank, fixed) == fixed, tag + " changed controls")
            common = (r["libtorch_npu"], r["switches"], ds, conf)
            check(reference.setdefault("common", common) == common, tag + " different builds or switches")
            base_loss = reference.setdefault(("loss", rank), m["last_loss"])
            check(abs(m["last_loss"] - base_loss) <= .001, tag + " final loss deviation")
            for step, item in enumerate(v["steps"], 1):
                check(item["step"] == step, tag + " step order")
                fields = delta(item, f"{tag}/step{step}")
                check(last_ends.get(rank, 0) < fields["start_mono_ns"], tag + " nonserial calls")
                last_ends[rank] = fields["stop_mono_ns"]
                start.append(fields["start_mono_ns"])
                end.append(fields["stop_mono_ns"])
                rows.append(dict(run=run, rank=rank, device=rank + 6, lookup=lookup, step=step,
                                 warmup=int(step <= 2), **fields))
        check(prev_run_end < min(start), run + " unexpected run order")
        prev_run_end = max(end)
    return rows


def summarize(rows):
    legs, pairs = {}, []
    for run in ORDER:
        for dev in (6, 7):
            part = [r for r in rows if r["run"] == run and r["device"] == dev and not r["warmup"]]
            check(len(part) == 3, run + " expected 3 samples")
            legs[run, dev] = dict(run=run, device=dev, n=len(part),
                                  **{k: median(r[k] for r in part) for k in MEASURES},
                                  cpu_min_us=min(r["cpu_us"] for r in part),
                                  cpu_max_us=max(r["cpu_us"] for r in part),
                                  wall_max_us=max(r["wall_us"] for r in part),
                                  min_coverage=min(r["fraction"] for r in part),
                                  **{k: sum(r[k] for r in part)
                                     for k in ("voluntary", "involuntary", "changed_core")})
    for i, order in ((1, "BL"), (2, "LB")):
        for dev in (6, 7):
            b, l = (legs[f"p{k}{i}", dev] for k in ("b", "l"))
            pair = dict(order=order, device=dev)
            for key in MEASURES:
                pair[key + "_b"] = b[key]
                pair[key + "_l"] = l[key]
                if key not in ("ipc", "front_pct", "back_pct", "l1i_mpki", "l1d_mpki"):
                    pair[key + "_saved_pct"] = 100 * (1 - l[key] / b[key]) if b[key] else None
            pair["pmu_gate_only"] = (int(pair["cpu_us_saved_pct"] >= 50 and
                                         all(l[k] < b[k] for k in ("inst", "l1i", "l1d"))) if dev == 7 else None)
            pairs.append(pair)
    return list(legs.values()), pairs


def main(root, out):
    rows = collect(root)
    legs, pairs = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "pmu_calls.csv", rows)
    save(out / "pmu_medians.csv", legs)
    save(out / "pmu_pairs.csv", pairs)
    for p in pairs:
        print(f"{p['order']} NPU{p['device']} CPU {p['cpu_us_b']:.2f} -> {p['cpu_us_l']:.2f} us, "
              f"saved {p['cpu_us_saved_pct']:.2f}%, INST {p['inst_saved_pct']:.2f}%, "
              f"PMU gate only {p['pmu_gate_only']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing pb1, pl1, pl2, pb2 and logs")
    parser.add_argument("out", type=Path, help="output CSV directory")
    args = parser.parse_args()
    main(args.root, args.out)
