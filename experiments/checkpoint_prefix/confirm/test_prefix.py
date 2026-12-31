"""Offline PREFIX regression. Mutate in-memory copies only. No trainer or device calls."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
from unittest.mock import patch

import paired_summary_sc as s
import audit_direct as direct


def bad_audit(data, leg, **changes):
    bad = deepcopy(data)
    bad["hits"][leg][0].update(changes)
    try:
        s.validate_audit(bad, "bf")
    except ValueError:
        return
    raise AssertionError(("unexpected acceptance", leg, changes))


def validate_direct(data):
    # All-off replay counters on both ranks, with PRIVATE and PREFIX explicitly disabled.
    log = ["POLICY default default 0 6,7","SCRATCH_CONF 0","EPOCH_CONF 0","RETIRE_CONF 0",
           "FIRST_NODE 0","PRIVATE_CONF 0","PREFIX_CONF 0","DEMAND 0","ADDR_CONF INPUT 0 AUDIT 1",
           "EVENT_REUSE 0 PROGRESS 0","CHECKPOINT_SIDE 0 AUDIT 1 INTEGRAL 0","variant sca 00000 mode audit",
           f"{s.ELF}  {s.LIB}"]
    log.extend("e"*64+"  "+p for p in (s.CKPT,"variant-sca.sh","run.sh","launch.sh"))
    log.extend("NPU_CKPT_SIDE "+json.dumps(dict(rank=str(i), enabled=False,
               file="/simulated/"+s.CKPT, fallback_disabled=140)) for i in (0,1))
    body = "\n".join(log)+"\n"
    template = data["hits"]["vf"][0]
    with patch.object(direct, "sha", lambda path: "e"*64):
        rows = list(direct.nonstaged("va1", body, template))
        s.check(all(x["first"] == "off" and x["write_mask"] == "0x0"
                    and x["fallback_disabled"] == 140 for x in rows), rows)
        for k in ("PRIVATE_CONF", "PREFIX_CONF"):
            try:
                list(direct.nonstaged("va1", body.replace(k+" 0",k+" 1"), template))
            except ValueError:
                continue
            raise AssertionError(k)


def test(root):
    for key in ("scratch.sha256","protocol.sha256","rescreen/input.sha256","numeric.csv",
                "hits.csv","audit_scratch.json","refs/prefix_check.json"):
        s.check(s.sha(root/key) == s.EXPECTED[key], key)
    s.check(s.sha(root/s.CKPT) == s.CHECKPOINT, s.CKPT)
    data = s.load(root/"audit_scratch.json")
    s.validate_audit(data, "bf")
    with (root/"hits.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    s.check(rows==[{k:str(v) for k,v in x.items()} for n in ("vb1","vf","vb2")
                   for x in data["hits"][n]], "hits.csv mismatch")
    x = data["hits"]["vf"][0]
    for i in range(140):
        bad_audit(data, "vf", write_mask=hex(int(x["write_mask"],16) ^ (1<<i)))
    keys = ("stage","ready","replay","joined","input_record","unpack_record","integer_calls",
            "integer_prefix_mark","integer_prefix_factory","integer_prefix_write",
            "integer_prefix_input","integer_prefix_op_aten.scatter_add_.default")
    for k in keys:
        bad_audit(data, "vf", **{k:x[k]+1})
    bad_audit(data,"vb1",integer_prefix_write=1)
    bad_audit(data,"vb2",integer_calls=1)
    validate_direct(data)
    print("PREFIX_AUDIT_OK 6 rows, 154 rejected mutations, all-off flags checked")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    test(parser.parse_args().root)
