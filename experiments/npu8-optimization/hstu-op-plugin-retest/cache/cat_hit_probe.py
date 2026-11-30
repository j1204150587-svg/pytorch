"""Validate outputs of actual 910 long-Cat cache hits with changing values and live output/storage."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu


def bits(tensor):
    return tensor.view(torch.int16)


def latest(path):
    rows=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    return [r for r in rows if r["op"]=="aclnnCat"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="npu:0")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    assert os.environ["NPU_OP_PLUGIN_LONG_KEY"]=="wide"
    logfile=Path(os.environ["NPU_OP_PLUGIN_LONG_KEY_LOG"])
    assert not logfile.exists(),"use a fresh native events path"
    sizes=json.loads(Path(__file__).with_name("host88-cat-shapes.json").read_bytes())
    assert len(sizes)==1052 and sum(sizes)==4380544
    torch.npu.set_device(args.device)
    refs=[]
    pools=[]
    for seed in (911,912):
        h=torch.randint(-512,513,(sum(sizes),),generator=torch.Generator().manual_seed(seed)).bfloat16()
        h[:4]=torch.tensor([float("nan"),float("inf"),float("-inf"),-0.0],dtype=torch.bfloat16)
        refs.append(h)
        pools.append(h.to(args.device))
    # Build both storage patterns and keep them alive before collecting cache lookups.
    shared=[list(pool.split(sizes)) for pool in pools]
    independent=[[x.clone() for x in chunks] for chunks in shared]
    torch.npu.synchronize()
    outputs=[]
    evidence=[]
    for label,patterns in (("flat_views",shared),("independent",independent)):
        for index in (0,0,1,1,0,1,0,1):
            before=latest(logfile)
            result=torch.cat(patterns[index])
            torch.npu.synchronize()
            after=latest(logfile)
            assert len(after)==len(before)+1 and after[-1]["lookup"]=="wide_v1"
            row=after[-1]
            outputs.append((result,refs[index]))
            evidence.append(dict(layout=label,source=index,ordinal=row["ordinal"],
                                 effective_hash=row["effective_hash"],hit=bool(row["executor_hit"]),
                                 changed_addresses=row["address_changes_vs_previous"]))
    for actual,expected in outputs:
        assert torch.equal(bits(actual.cpu()),bits(expected)),"changed source values or overwritten older output"
    changed=sum(r["hit"] and r["changed_addresses"]>=1052 for r in evidence)
    report={"bitwise_equal":True,"cases":evidence,"hits_with_1052_or_more_rebound_addresses":changed,
            "device":args.device,"sizes_sum":sum(sizes)}
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    if not changed:
        raise RuntimeError("actual hit with changed input storage not demonstrated; inspect captured rows")


if __name__=="__main__":
    main()

