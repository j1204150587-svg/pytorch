"""Read-only profile replay for the paired B/L allocator admission experiment."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
from statistics import mean, median
import sys
import tarfile

sys.dont_write_bytecode = True
from producer import STEPS, distributions, need, one, producers
from submission import Submissions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORY = ROOT.parent/"Qwen3-MoE-Infra67-residue"
TOOL_HASH = {
    "compare.py": "087128931da81589ea6c4ba8e45c3bbcb77bb7eb56ffc94eb0c43e8803b48b4c",
    "control/audit.py": "4201b8d26aac68efa3731852e16019fff8a90820b9718dd275976dcfbad59b46",
}
FIXTURES = [
    ("preview.tgz", "traces.sha256", "db", "827b2b8d8756d704a65b069e5c9090826263c7ca66c165d35bf05ddd1ddef78c"),
    ("reverse.tgz", "reverse_inputs.sha256", "d2b", "fbdbc635f0de5337d854b12e501a13db787532c283a7288ac218c31d9c8f6d18"),
]
DEVICES = (6, 7)
RUNS = ("db", "dl", "d2l", "d2b")
FILES = ("trace_view.json", "kernel_details.csv", "step_trace_time.csv")
WINDOWS = ("cast_to_wait_ms", "cast_to_both_writes_ms")
DEVICE_FIELDS = (*WINDOWS, "pre_ag_ms", "input_copy_ms", "ag_ms", "ag_exposed_ms",
                 "ag_to_wait_end_ms", "ag_launch_lead_ms", "kernel_union_ms",
                 "stage_ms", "stage_free_ms", "stage_computing_ms", "cast_to_both_writes_free_ms")


def tool(folder, name):
    path = folder/name
    need(sha256(path.read_bytes()).hexdigest() == TOOL_HASH[name], "unexpected analyzer", path)
    spec = importlib.util.spec_from_file_location("residue_"+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source(archive, manifest, runs, lock, fixture, out):
    raw = manifest.read_bytes()
    h = sha256(raw).hexdigest()
    need(not lock or h == lock.lower(), "manifest digest", manifest)
    expected = {}
    want = {(run, rank, name) for run in runs for rank in ("rank000", "rank001") for name in FILES}
    for line in raw.decode("utf-8-sig").splitlines():
        checksum, path = line.split("  ", 1)
        path = path.removeprefix("./")
        parts = path.split("/")
        if fixture and parts[0] not in runs:
            continue
        key = parts[0], parts[1], parts[-1]
        need(key in want and path not in expected, "duplicate or unexpected input", key)
        want.remove(key)
        expected[path] = checksum
    need(not want, "missing manifest entries", want)
    with archive.open("rb") as fp:
        blob_hash = sha256()
        for block in iter(lambda:fp.read(1<<20), b""):
            blob_hash.update(block)
    out["sources"].append(dict(archive=archive.name, archive_sha256=blob_hash.hexdigest(),
        manifest=manifest.name, manifest_sha256=h, pinned=bool(lock), selected=len(expected)))
    pending = defaultdict(dict)
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            path = m.name.removeprefix("./")
            parts = path.split("/")
            if fixture and parts[0] not in runs:
                continue
            need(m.isfile() and path in expected, "unexpected member", path)
            raw = tar.extractfile(m).read()
            actual = sha256(raw).hexdigest()
            need(expected.pop(path) == actual, "SHA mismatch", path)
            run, d, name = parts[0], 6+int(parts[1][-1]), parts[-1]
            out["inputs"].append(dict(run=run, device=d, file=path, sha256=actual, manifest_sha256=h))
            pending[run,d][name] = raw
            if len(pending[run,d]) == len(FILES):
                yield run, d, pending.pop((run,d))
            del raw
    need(not pending and not expected, "missing inputs", list(expected))


def choose(rows, run, d, step=None):
    return [x for x in rows if x["run"] == run and x["device"] == d and
            (step is None or x["step"] == step)]


def enrich(tag, out):
    a = tag["run"], tag["device"], tag["step"]
    w = one(choose(out["windows"], *a), tag, "window")
    q = one(choose(out["producer"], *a), tag, "producer")
    links = choose(out["links"], *a)
    def pick(name):
        return one((x for x in links if x["role"] == name), tag, name)
    ag, ret, post = pick("allgather"), pick("return_wait"), pick("first_zero")
    need(q["c10d_us"] == w["c10d_us"] and q["ag_cid"] == ag["queue"] and
         q["ag_enqueue_ns"] == ag["enqueue_ns"] and q["hccl_acl_ns"] == ag["acl_ns"] and
         q["hccl_acl_end_ns"] == ag["acl_end_ns"], tag, "producer/communication mismatch")
    copy = pick("input_copy") if tag["device"] == 7 else None
    if copy:
        need(q["copy_cid"] == copy["queue"] and
             copy["acl_ns"] <= q["copy_hostargs_ns"] < copy["acl_end_ns"], tag, "copy scope")
    def lead(x):
        return (x["device_ns"]-x["dequeue_end_ns"])/1e6
    ready = copy["device_end_ns"] if copy else w["cast_end_ns"]
    row = dict(**tag, c10d_us=q["c10d_us"], mem_calls=q["mem_calls"], mem_us=q["get_mem_info_us"],
        mem_to_empty_us=q["mem_to_empty_us"], pta_return_to_cast_end_ms=(w["cast_end_ns"]-q["end_ns"])/1e6,
        copy_pop_to_cast_end_ms=(w["cast_end_ns"]-copy["dequeue_end_ns"])/1e6 if copy else "",
        ag_pop_to_input_ready_ms=(ready-ag["dequeue_end_ns"])/1e6,
        wait_pop_to_input_ready_ms=(ready-ret["dequeue_end_ns"])/1e6,
        first_zero_pop_to_wait_end_ms=(w["wait_end_ns"]-post["dequeue_end_ns"])/1e6,
        copy_pop_lead_ms=lead(copy) if copy else "", ag_pop_lead_ms=lead(ag),
        wait_pop_lead_ms=lead(ret), first_zero_pop_lead_ms=lead(post),
        cast_to_copy_us=(copy["device_ns"]-w["cast_end_ns"])/1e3 if copy else "",
        ready_to_ag_us=(w["ag_ns"]-ready)/1e3,
        wait_to_first_zero_us=(w["resume_ns"]-w["wait_end_ns"])/1e3,
        **{k:w[k] for k in DEVICE_FIELDS})
    row["lead_positive"] = min(row[k] for k in row if (k.endswith("pop_lead_ms") or
        "_pop_to_" in k or k == "pta_return_to_cast_end_ms") and row[k] != "") > 0
    out["critical"].append(row)
    ds = [x for x in out["destroy"] if x["sample"] == a[0] and x["device"] == a[1]
          and x["role"] == "only_destroy"]
    for key,lo,hi in (("producer", q["start_ns"], q["end_ns"]),
                      ("submit", ag["enqueue_ns"], ret["dequeue_end_ns"]),
                      ("device", w["cast_end_ns"], w["writes_end_ns"])):
        need(hi > lo, tag, key)
        v = dict(**tag, window=key, start_ns=lo, end_ns=hi)
        for col in ("enqueue", "dequeue"):
            matches = [(x["cid"], max(0, min(x[col+"_end_ns"],hi)-max(x[col+"_ns"],lo)))
                       for x in ds if x[col+"_ns"] < hi and x[col+"_end_ns"] > lo]
            v[col+"_count"] = len(matches)
            v[col+"_us"] = sum(t for _, t in matches)/1e3
            v[col+"_ids"] = "|".join(str(i) for i,_ in matches)
        out["exposure"].append(v)


def process(run, d, data, out, cmp, audit, errors):
    stamp = dict(run=run, device=d)
    raw = data[FILES[0]]
    trace = one((r for r in choose(out["inputs"], run, d) if r["file"].endswith(FILES[0])), stamp)
    # Both arms are plain residue B for placement. Never drop a copy, API or physical task.
    seq = cmp.process(run, d, data, False, out, errors)
    original = one(choose(out["submitted"], run, d), stamp)
    need(all(original[k] == 0 for k in ("removed_queue", "removed_kernels", "removed_acl",
        "aten_in_temp_scope")), stamp, "no filtering allowed")
    cleanup = defaultdict(list)
    rec = audit.process(run, d, trace["file"], trace["sha256"], raw, cleanup)
    for table, rows in cleanup.items():
        if rows:
            out["queue" if table == "summary" else table].extend(rows)
    need(rec[0]["raw"] == seq["queue"] and rec[0]["acl_raw"] == seq["acl"] and
         not cleanup["copies"], stamp, "independent audit mismatch")
    seq["attributed"] = producers(run, d, raw, out, Submissions())
    step_rows = choose(out["steps"], run, d)
    for k, field in (("non_event","non_event"), ("hostargs","hostargs"), ("handle","handle"),
                     ("memcpy","copies"), ("raw_queue","enqueue"), ("physical","physical")):
        total = sum(r[k] for r in step_rows)+(3 if k == "physical" else 0)
        need(total == original[field], stamp, k, total, original[field])
    for step in STEPS:
        enrich(dict(**stamp, step=step), out)
    segments = choose(out["producer"], run, d)
    expected = int(d == 7)
    if any(x["mem_calls"] != expected for x in segments):
        errors.append(f"{stamp} unexpected aclrtGetMemInfo count inside c10d")
    p50 = median(x["c10d_us"] for x in segments)
    snap = [x["mem_to_empty_us"] for x in segments if x["mem_to_empty_us"] != ""]
    ceiling = median(x["c10d_us"]-x["mem_to_empty_us"] for x in segments) if len(snap)==3 else None
    out["host"].append(dict(**stamp, count=len(segments), c10d_p50_us=p50,
        get_mem_info_p50_us=median(x["get_mem_info_us"] for x in segments),
        mem_share_min_pct=min(x["mem_share_pct"] for x in segments),
        mem_share_max_pct=max(x["mem_share_pct"] for x in segments),
        mem_to_empty_p50_us=median(snap) if snap else "",
        c10d_without_gap_p50_us=round(ceiling,6) if ceiling is not None else "",
        max_gap_reduction_pct=100*(1-ceiling/p50) if ceiling is not None else ""))
    print(run, d, "verified", flush=True)
    return seq, rec


def compare(left, right, order, seq, rec, out, audit, errors, fixture):
    result = dict(order=order, control=left, comparison=right)
    for d in DEVICES:
        pair = dict(**result, device=d)
        a, b = seq[left,d], seq[right,d]
        checks = {"same_"+k:a[k] == b[k] for k in a}
        for k, ok in checks.items():
            if not ok and k != "same_queue":
                errors.append(f"{pair} {k} failed")
        try:
            audit.compare(left, right, d, rec, out)
            diagnostic = out["comparison"][-1]
            strict = all(diagnostic[k] for k in ("same_raw", "same_raw_enqueue_time", "same_raw_dequeue"))
            q = dict(raw_queue_delta=diagnostic["raw_delta"], destroy_delta=diagnostic["destroy_delta"],
                differing_slots=diagnostic["different_slots"], full_queue_equal=strict,
                queue_difference="none" if strict else "destroy_only_producers")
        except ValueError as e:
            errors.append(f"{pair} unclassified queue difference {e}")
            q = dict(raw_queue_delta=len(b["queue"])-len(a["queue"]), destroy_delta="",
                     differing_slots="", full_queue_equal=False, queue_difference="unresolved")
        rows = [choose(out["critical"], run, d) for run in (left, right)]
        p, r = (median(x["c10d_us"] for x in g) for g in rows)
        row = dict(**pair, **checks, **q, control_c10d_p50_us=p, comparison_c10d_p50_us=r,
            c10d_p50_reduction_pct=100*(p-r)/p,
            c10d_50pct_pass=(r*2 <= p) if d == 7 and not fixture else "",
            positive_leads=all(x["lead_positive"] for g in rows for x in g))
        for field in DEVICE_FIELDS:
            x, y = (mean(z[field] for z in g) for g in rows)
            row.update({"control_"+field:x, "comparison_"+field:y, "saved_"+field:x-y})
        out["checks"].append(row)
        if d == 7:
            result.update({k:row[k] for k in ("control_c10d_p50_us", "comparison_c10d_p50_us",
                "c10d_p50_reduction_pct", "c10d_50pct_pass")})
    for metric in WINDOWS:
        saved = []
        for step in STEPS:
            slow = [max(one(choose(out["critical"], arm, d, step), step)[metric] for d in DEVICES)
                    for arm in (left, right)]
            saved.append(slow[0]-slow[1])
            out["slower"].append(dict(order=order, control=left, comparison=right, step=step,
                metric=metric, control_ms=slow[0], comparison_ms=slow[1], saved_ms=saved[-1]))
        result["slower_saved_"+metric] = mean(saved)
        result["each_rank_saved_"+metric] = all(
            x["saved_"+metric] >= 7.6 for x in out["checks"] if x["order"] == order)
    return result


def write(out, summary, folder, check):
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    def save(name, data):
        path = folder/name
        if check:
            need(path.read_bytes() == data, "non-reproducible output", path)
        else:
            path.write_bytes(data)
    for name, rows in out.items():
        if not rows:
            continue
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        save(name+".csv", buf.getvalue().encode("utf8"))
    save("summary.json", (json.dumps(summary, indent=2, allow_nan=False)+"\n").encode("utf8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=ROOT/"preview.tgz")
    cli.add_argument("--manifest", type=Path, default=ROOT/"refs"/"traces.sha256")
    cli.add_argument("--manifest-sha256", help="pin the independently retrieved manifest digest")
    cli.add_argument("--self-test", action="store_true", help="use residue db and d2b, no candidate")
    cli.add_argument("--residue", type=Path, default=HISTORY)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    cmp, audit = [tool(args.residue/"l2", name) for name in TOOL_HASH]
    out, seq, rec, errors = defaultdict(list), {}, {}, []
    if args.self_test:
        files = [(args.residue/arc, args.residue/"refs"/sha, [run], lock)
                 for arc,sha,run,lock in FIXTURES]
        runs, pairs = ("db","d2b"), [("db","d2b","BB")]
    else:
        files = [(args.archive, args.manifest, RUNS, args.manifest_sha256)]
        runs, pairs = RUNS, [("db","dl","BL"), ("d2b","d2l","LB")]
    for arc, sha, names, lock in files:
        for run, d, data in source(arc, sha, names, lock, args.self_test, out):
            seq[run,d], rec[run,d] = process(run, d, data, out, cmp, audit, errors)
            del data
    need(set(seq) == {(r,d) for r in runs for d in DEVICES}, "missing run")
    distributions(out)
    results = [compare(a,b,o,seq,rec,out,audit,errors,args.self_test) for a,b,o in pairs]
    if args.self_test:
        row = results[0]
        need(row["control_c10d_p50_us"] == 1525.32 and row["comparison_c10d_p50_us"] == 1549.73,
             "historical c10d medians")
        need([r["raw_queue_delta"] for r in out["checks"]] == [4,2], "historical queue delta")
    pinned = all(r["pinned"] for r in out["sources"])
    summary = dict(self_test=args.self_test, runs=runs, sources=out["sources"],
        checksums=TOOL_HASH, checked_files=len(out["inputs"]), verified_manifest_digests=pinned,
        pairs=results, structural_pass=not errors, errors=errors,
        full_queue_equal=all(x["full_queue_equal"] for x in out["checks"]),
        all_leads_positive=all(x["lead_positive"] for x in out["critical"]),
        c10d_screen_pass=not args.self_test and pinned and not errors and
            all(x["c10d_50pct_pass"] for x in results),
        device_both_endpoints_7_6ms=not args.self_test and pinned and not errors and
            all(x["each_rank_saved_"+m] for x in results for m in WINDOWS),
        pmu_and_training_evaluated=False)
    folder = args.out or HERE/("baseline" if args.self_test else "replay")
    write(out, summary, folder, args.check)
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
