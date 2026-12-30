"""After successful BS, compare two new all-off audits to the original S.

Run on the original host's training container with NumPy, or use --check from
the unpacked experiment root with those original logs, samples and scripts.
This script never launches a training job.
"""
import argparse
import json
from pathlib import Path
import re
import sys

from paired_summary_sc import (CHECKPOINT, ELF, check, load, require_prior, validate_audit)


def disabled(name, log, template):
    check("NPU_STAGE_HIT " not in log, (name, "unexpected input staging"))
    counters = [json.loads(x) for x in re.findall(r'NPU_CKPT_SIDE (\{[^{}]+\})', log)]
    check(len(counters) == log.count("NPU_CKPT_SIDE ") == 2 and
          {x["rank"] for x in counters} == {"0","1"}, (name, "missing audit counters"))
    for x in sorted(counters, key=lambda item:item["rank"]):
        check(not x["enabled"] and x.get("fallback_disabled")==140 and
              x["file"].endswith("/overlay/checkpoint_scratch.py") and
              all(v == 0 for k,v in x.items() if k not in ("pid","enabled","rank","file","fallback_disabled")),
              (name,"unexpected feature",x))
        row = dict.fromkeys(template,0)
        row.update(run=name,device=6+int(x["rank"]),fallback_disabled=x["fallback_disabled"])
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="replay without rewriting the result")
    args = parser.parse_args()
    root, output = Path("."), Path("audit_direct.json")
    check(args.check or not output.exists(), "use --check to replay the existing direct audit")
    last = require_prior(root)
    sys.path.insert(0,str(root.resolve()))
    sys.path.insert(0,str((root/"validation").resolve()))
    import validate
    import audit
    report = dict(elf=ELF, ckpt=CHECKPOINT, legs={}, hits={}, numeric={})
    ref = {}
    for name in ("vs","va1","va2"):
        t,log = validate.leg(name,"audit",ref)
        if name=="vs":
            rows = list(validate.hits(name,log))
            earlier = load(root/"audit_scratch.json")
            check(t==earlier["legs"][name] and rows==earlier["hits"][name], "S audit changed")
        else:
            rows = list(disabled(name,log,report["hits"]["vs"][0]))
            start,stop = [(root/(name+suffix)).read_text(encoding="utf8").splitlines()[0]
                          for suffix in (".before",".after")]
            check(last<=start<=stop, ("nonserial direct audit", name))
            last = stop
        report["legs"][name] = t
        report["hits"][name] = rows
    for left,right in (("va1","va2"),("va1","vs"),("va2","vs")):
        pair = report["numeric"][left+"-"+right] = {}
        for rank in (0,1):
            row, details = audit.compare(root,left,right,rank)
            pair[str(rank)] = details
            print(row)
    validate_audit(report,"as")
    if args.check:
        check(load(output)==report,"direct audit differs")
    else:
        with output.open("xb") as f:
            f.write((json.dumps(report,indent=2,allow_nan=False)+"\n").encode("utf8"))
    print("SCRATCH_DIRECT_AUDIT_OK")


if __name__=="__main__":
    main()
