"""Summarize actual per-process lookup results before deciding whether a wider key is warranted."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path


def summarize(paths):
    lanes=defaultdict(list)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            r=json.loads(line)
            lanes[str(path),r["pid"],r["tid"],r["op"]].append(r)
    results=[]
    for (path,pid,tid,op),rows in lanes.items():
        rows.sort(key=lambda r:r["ordinal"])
        assert [r["ordinal"] for r in rows]==list(range(1,len(rows)+1)), "duplicate or missing lookup"
        for r in rows:
            if r["complete"]:
                assert r["has_api"] and r["can_use"] and not r["invalid_field"]
                assert not r["key_bytes"]>8192 or r["stock_hash"]=="0"
        eligible=[r for r in rows if r.get("lookup","stock")=="stock" and r["complete"] and r["key_bytes"]>8192 and not r["executor_hit"]]
        repeat=[r for r in eligible if r["equal_prior_index"]>=0]
        wide=[r for r in rows if r.get("lookup")=="wide_v1"]
        results.append(dict(source=path,pid=pid,tid=tid,operator=op,requests=len(rows),
            can_use=sum(r["can_use"] for r in rows),has_api=sum(r["has_api"] for r in rows),
            input_counts=dict(Counter(r["items"] for r in rows)),key_lengths=dict(Counter(r["key_bytes"] for r in rows)),
            complete=sum(r["complete"] for r in rows),overflowed_stock_miss=len(eligible),executor_hits=sum(r["executor_hit"] for r in rows),
            exact_prior_full_key_and_stock_miss=len(repeat),repeat_with_address_change_vs_previous=sum(r["address_changes_vs_previous"]>0 for r in repeat),
            wide_requests=len(wide),wide_hits=sum(r["executor_hit"] for r in wide),
            distinct_wide_hashes=len({r["effective_hash"] for r in wide}),zero_wide_hashes=sum(r["effective_hash"]=="0" for r in wide),
            unique_prior_indices=sorted({r["equal_prior_index"] for r in repeat}),
            registered_defined_tensor_counts=dict(Counter(r["registered_defined_tensors"] for r in rows)),
            eligible_to_probe_wide=bool(repeat)))
    if not results: raise ValueError("no diagnostic records")
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl",nargs="+",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=json.dumps(summarize(args.jsonl),indent=2)+"\n"
    if args.out: args.out.write_text(data,encoding="utf-8")
    print(data,end="")

