"""Verify S/U in both orders. --self-test only reads the two historical S legs."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import audit
import base
import ingest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def self_test(path):
    args = argparse.Namespace(
        archive=path / "preview.tgz", manifest=path / "inputs.sha256",
        archive_sha256="4fdc96f3529b086c8603325f990f70a6dc0f03cff0bd278be009cd240fb332d1",
        manifest_sha256="94ece89c60c9d22388e5c27ba61426d1097cd47f8f8038e992a91143bdcc8d96")
    history = ("cdb", "cds", "cd2s", "cd2b")
    out, seq, merged = defaultdict(list), {}, {}
    for run, device, files, refs in ingest.sources(args, out, runs=history):
        if run.endswith("s"):
            seq[run, device] = audit.process(run, device, files, refs, out)
            merged[run, device] = base.aggregate(run, device, out)
            print("Historical S only", run, device, flush=True)
        del files
    for device in ingest.DEVICES:
        base.compare("cds", "cd2s", "SS", device, seq, merged, out, False)
        audit.per_step("cds", "cd2s", "SS", device, out)
    base.timing(out)
    base.account(out, pairs=(("cds", "cd2s", "SS"),))
    ingest.require(not out["issues"], out["issues"][:6])
    ingest.require(len(out["coverage"]) == 336 and len(out["event_changes"]) == 6 and
                   len(out["checks"]) == 2 and out["step_latency"], "incomplete historical S")
    # Adversarial comparisons mutate only an in-memory copy of one signature.
    for key in ("event_slots", "stream_all", "queue_except_destroy", "launch_and_events", "aten_outer"):
        broken = dict(seq)
        leg = broken["cd2s", 6] = dict(seq["cd2s", 6])
        leg[key] = leg[key][1:]
        fake = defaultdict(list, submitted=out["submitted"])
        base.compare("cds", "cd2s", "SS", 6, broken, merged, fake, True)
        ingest.require(any("mismatch " + key in item["test"] for item in fake["issues"]),
                       "failed to reject missing signature", key)
    print("L2_SELF_TEST_OK historical SS only, four rank exports, 336 frames, five rejection tests")


def run(args):
    out, summary = base.analyze(args)
    for left, right, order in base.PAIRS:
        for device in ingest.DEVICES:
            try:
                audit.per_step(left, right, order, device, out)
            except Exception as exc:
                base.exception(out, left + "/" + right, device, exc)
    for key, count in (("checks", 8), ("coverage", 672), ("event_changes", 12),
                       ("pairs", 4), ("steps", 24), ("counts", 24), ("aten_scopes", 8)):
        audit.mark(out, {}, "verified " + key, len(out[key]), count)
    scripts = [HERE / (stem + ".py") for stem in
               ("analyze", "audit", "base", "costs", "ingest", "review", "windows")]
    summary.update(structural_pass=not out["issues"], issue_count=len(out["issues"]),
                   first_issue=next(iter(out["issues"]), None),
                   su_us_fewer_mode_spans=all(r["saved_forward_mode_spans"] > 0
                                               for r in out["pairs"]),
                   scripts={s.name: sha256(s.read_bytes()).hexdigest() for s in scripts})
    if out["issues"]:
        for key in summary:
            if key.startswith("su_us_"):
                summary[key] = False
    base.report(args, out, summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    if out["issues"]:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "preview.tgz")
    parser.add_argument("--manifest", type=Path, default=ROOT / "refs/traces.sha256")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--archive-sha256")
    parser.add_argument("--out", type=Path, default=HERE / "replay")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--history", type=Path, default=ROOT.parent / "Qwen3-MoE-Infra67-epoch/bs_l2")
    args = parser.parse_args()
    if args.self_test:
        return self_test(args.history)
    if not args.archive_sha256 or not args.manifest_sha256:
        parser.error("provide --archive-sha256 and --manifest-sha256 from the capture log")
    args.out = args.out.resolve()
    if HERE not in args.out.parents:
        parser.error("--out must be under retire/l2")
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
