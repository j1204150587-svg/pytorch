"""Independent ST and TS Level2 replay for the checkpoint epoch experiment."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from adapt import HERE, HISTORY, OLD, PAIRS, PIN, base, ingest
import audit

ROOT = HERE.parent


def self_test():
    """Historical S only. Exercise the slot checks in memory, no performance results."""
    ingest.RUNS = HISTORY
    args = argparse.Namespace(self_test=False,archive=OLD/"preview.tgz",manifest=OLD/"refs/traces.sha256",
        archive_sha256="dda78afb9d254d3a5bab86c284a0438808d121211b227745bef9f904b737fedc",
        manifest_sha256="78e9222dbdc8091677402881069213dc45f871f331f67a93d52b16c41ac38fe6")
    out = defaultdict(list)
    for r,d,files,refs in ingest.sources(args,out):
        if r!="ds" or d!=6:
            continue
        seq = audit.process(r,d,files,refs,out)
        base.aggregate(r,d,out)
        base.timing(out)
        ingest.require(not out["issues"],out["issues"][:3])
        ingest.require(len(out["coverage"])==84 and len(out["latency"])>0,"incomplete S")
        # Positive and negative slot tests use lists, never an edited trace.
        mock = defaultdict(list)
        removed = {"sort_record","div_record","cast_record","inverse_input_wait"}
        for name in ("links","events"):
            mock[name] = [dict(x,run="test_t") for x in out[name] if x["role"] not in removed]
        kept = dict(event_slots=seq["retained_events"])
        audit.event_checks("test_t",6,kept,mock)
        ingest.require(not mock["issues"],mock["issues"][:3])
        mock["events"].insert(0,dict(out["events"][0],run="test_t"))
        audit.event_checks("test_t",6,kept,mock)
        ingest.require(any(x["test"]=="deleted event slots present" for x in mock["issues"]),
                       "unexpected record went undetected")
    ingest.require(len(out["coverage"])==84,"no matching historical S")
    print("PASS historical S ds/6, 84 frames. In-memory deletion and extra-record tests only.")


def run(args):
    out,summary = base.analyze(args)
    for left,right,order in PAIRS:
        for d in ingest.DEVICES:
            try:
                audit.per_step(left,right,order,d,out)
            except Exception as e:
                base.exception(out,left+"/"+right,d,e)
    audit.mark(out,{},"verified coverage",len(out["coverage"]),672)
    audit.mark(out,{},"verified per step comparisons",len(out["event_changes"]),12)
    summary.update(structural_pass=not out["issues"],issue_count=len(out["issues"]),
                   first_issue=next(iter(out["issues"]),None),dependencies=PIN)
    if out["issues"]:
        for key in summary:
            if key.startswith("st_ts_"):
                summary[key] = False
    base.report(args,out,summary)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    if out["issues"]:
        raise SystemExit(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ROOT/"preview.tgz")
    p.add_argument("--archive-sha256")
    p.add_argument("--manifest",type=Path,default=ROOT/"refs/traces.sha256")
    p.add_argument("--manifest-sha256")
    p.add_argument("--out",type=Path,default=HERE/"replay")
    p.add_argument("--check",action="store_true")
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if not args.manifest_sha256 or not args.archive_sha256:
        p.error("need --manifest-sha256 and --archive-sha256 from the capture logs")
    args.out = args.out.resolve()
    if HERE not in args.out.parents:
        p.error("output must be inside epoch/l2")
    if not args.check:
        args.out.mkdir(parents=True,exist_ok=False)
    run(args)


if __name__=="__main__":
    main()
