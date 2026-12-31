"""Validate post-BF all-off audits, or explicitly triggered single-feature audits.

No device jobs are launched by this Python module. Use --check to replay from
the complete unpacked experiment root, after rescreen/clean.py --check.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import sys

from paired_summary_sc import (ARMS, CHECKPOINT, ELF, GROUPS, PRIOR, audit_legs, audit_name, check, check_trigger,
                               load, read, require_prior, sha, validate_audit)


def nonstaged(name, log, template):
    k = name[1]
    side,stage,prefix = ARMS[k]
    check(not stage and "NPU_STAGE_HIT " not in log,(name,"unexpected input staging"))
    lines = log.splitlines()
    for marker in ("POLICY default default 0 6,7","SCRATCH_CONF 0","EPOCH_CONF 0",
                   "RETIRE_CONF 0","FIRST_NODE 0","PRIVATE_CONF 0", f"PREFIX_CONF {prefix}",
                   "DEMAND 0","ADDR_CONF INPUT 0 AUDIT 1","EVENT_REUSE 0 PROGRESS 0",
                   f"CHECKPOINT_SIDE {side} AUDIT 1 INTEGRAL 0",f"variant sc{k} 00000 mode audit"):
        check([s for s in lines if s.startswith(marker.split()[0]+" ")]==[marker],(name,marker))
    for p in ("overlay/checkpoint_scratch.py",f"variant-sc{k}.sh","run.sh","launch.sh"):
        check(re.search(r"^"+sha(Path(p))+r"  (?:/[^ \r\n]*/)?"+re.escape(p)+r"$",log,re.M),(name,p))
    check(f"{ELF}  addr_pkg/torch_npu/lib/libtorch_npu.so" in lines,name)
    counters = [json.loads(x) for x in re.findall(r'NPU_CKPT_SIDE (\{[^{}]+\})',log)]
    check(len(counters)==log.count("NPU_CKPT_SIDE ")==2 and
          {x["rank"] for x in counters}=={"0","1"},(name,"missing audit counters"))
    for x in sorted(counters,key=lambda t:t["rank"]):
        check(x["enabled"]==bool(side) and x["file"].endswith("/overlay/checkpoint_scratch.py") and
              x.get("fallback_disabled",0)==140*(1-side),(name,"unexpected replay",x))

        row = {field:x.get(field,0) for field in template}
        raw_masks = tuple("prefix_"+key+"_mask" for key in ("factory1","factory2","write"))
        values = tuple(x.get(key,0) for key in raw_masks)
        full = (1<<140)-1
        later = full ^ ((1<<28)-1)
        allowed = ({(full,full,full):"full", (full,later,later):"partial",
                    (later,later,later):"fallback"} if prefix else {(0,0,0):"off"})
        check(values in allowed, (name,"masks",values))
        for field,value in zip(("factory1_mask","factory2_mask","write_mask"),values):
            row[field] = hex(value)
        check(all(not v or key in row or key in raw_masks or key in ("pid","enabled","rank","file","fallback_disabled")
                  for key,v in x.items()),(name,"unexpected feature",x))
        row.update(run=name,device=6+int(x["rank"]),first=allowed[values],fallback_disabled=140*(1-side))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=tuple(PRIOR),nargs="?",default="direct")
    parser.add_argument("--check",action="store_true",help="replay without rewriting the result")
    args = parser.parse_args()
    group = args.group
    arms = GROUPS[group]
    root,output = Path("."),Path(audit_name(arms))
    check(args.check or not output.exists(),"use --check for existing results")
    last = require_prior(root,group)
    if group!="direct":
        check_trigger(root,group)
    sys.path.insert(0,str(root.resolve()))
    sys.path.insert(0,str((root/"validation").resolve()))
    import validate
    import audit
    report = dict(elf=ELF,ckpt=CHECKPOINT,legs={},hits={},numeric={})
    ref = {}
    prior = load(root/("audit_scratch.json" if group=="direct" else "audit_direct.json"))
    template = load(root/"audit_scratch.json")["hits"]["vf"][0]
    known = ["vf"] if group=="direct" else ["va1","va2"]
    fresh = ["va1","va2","vf2"] if group=="direct" else [f"v{arms[1]}1",f"v{arms[1]}2"]
    for name in known+fresh:
        k = name[1]
        if k in "aod":
            key = "sc"+k
            validate.c.NAMES[key] = key
            validate.c.ARMS[key] = "00000"
            t = validate.c.read_run(root,name,key,"audit",ref)
            log = read(root/(name+".log"))
        else:
            t,log = validate.leg(name,"audit",ref)
        rows = list(validate.hits(name,log) if k=="f" else nonstaged(name,log,template))
        if name in known:
            check(t==prior["legs"][name] and rows==prior["hits"][name],("prior audit changed",name))
        else:
            start,stop = [read(root/(name+suffix)).splitlines()[0] for suffix in (".before",".after")]
            check(last<=start<=stop,("nonserial audit",name))
            last = stop
        report["legs"][name] = t
        report["hits"][name] = rows
    for left,right in combinations(audit_legs(arms),2):
        pair = report["numeric"][left+"-"+right] = {}
        for rank in (0,1):
            row,details = audit.compare(root,left,right,rank)
            pair[str(rank)] = details
            print(row)
    validate_audit(report,arms)
    encoded = (json.dumps(report,indent=2,allow_nan=False)+"\n").encode("utf8")
    if args.check:
        check(output.read_bytes()==encoded,"audit bytes differ")
    else:
        with output.open("xb") as f:
            f.write(encoded)
    print("CONFIRM_AUDIT_OK",group)


if __name__=="__main__":
    main()
