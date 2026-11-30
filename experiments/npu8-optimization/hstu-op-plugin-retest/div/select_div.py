"""Select a candidate only after checking exact per-call NPU receipts and BF16 semantics."""
import argparse
import json
from pathlib import Path
from statistics import median


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("micro",type=Path)
    args=parser.parse_args()
    read=lambda name:json.loads((args.micro/name).read_bytes())
    semantics=read("semantics.json")
    timing=read("timing.json")["records"]
    physics=read("physical.json")
    base={4:physics["D910_scalar_div_4"],5:physics["D910_scalar_div_5"]}
    expected=("BroadcastTo","RealDiv")
    for r in base.values():
        assert list(r["requests"].values())==["Enqueue@aclnnDivs"]*8
        assert r["launches_per_request"]==2 and sum(r["physical"].values())==16
        for component in set(expected):
            assert sum(count for k,count in r["physical"].items() if k.rsplit("_",1)[-1]==component)==8*expected.count(component)
    rows=[]
    for mode in ("scalar_mul","compact_div","compact_mul"):
        physical={s:physics[f"D910_{mode}_{s}"] for s in (4,5)}
        actual=[r["launches_per_request"] for r in physical.values()]
        assert all(set(base[s]["streams"])==set(physical[s]["streams"]) for s in base)
        compatible=mode in semantics["valid"]
        windows=[r for r in timing if r["variant"]==mode]
        benefit=median((1-r["B"]/r["A"])*100 for r in windows) if windows else None
        raw_equal=mode in semantics["fully_bitwise_equal"]
        nan_encoding=sum(r["differences"]["nan_encoding_only"] for r in semantics["checks"] if r["variant"]==mode)
        rows.append(dict(variant=mode,semantic_pass=compatible,raw_bf16_equal=raw_equal,
                         nan_encoding_only_different=nan_encoding,physical_launches_per_request=actual,
                         synchronized_micro_gain_pct=benefit,eligible=compatible and max(actual)<2))
    viable=sorted((r for r in rows if r["eligible"]),
                  key=lambda r:(max(r["physical_launches_per_request"]),not r["raw_bf16_equal"],-r["synchronized_micro_gain_pct"]))
    summary={"baseline_launches":2,"candidates":rows,"selected":viable[0]["variant"] if viable else None}
    (args.micro/"decision.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
