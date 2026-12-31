"""Isolated private scheduling Level0 diagnostics after failed formal input attribution."""
import argparse
import csv
from pathlib import Path
import sys
import time

from paired_sc import exclude, run_leg, save
from paired_summary_sc import (GROUPS, check, leg_names, load, load_compare, manifest_name, pin_files,
                               plan, read_leg, reduce_rows, sha, summarize, verify_live, compare_csv)

PURPOSE = "diagnostic_only_after_input_confounded"
def schedule(arms):
    return {key:order for key,(mode,order) in plan(arms).items() if mode=="profile"}


def names(group, key, trial, order):
    return ["diag_"+n for n in leg_names(group,key,trial,order)]


def source(root, group):
    original = root/manifest_name(group)
    summary = root/f"paired_{group}_summary.csv"
    state = load(original)
    check(state["group"]==group and state["arms"]==GROUPS[group],"default formal group required")
    order = schedule(state["arms"])
    check(list(state["blocks"]) == [k for k in plan(state["arms"]) if k not in order] and
          all(e["status"] in ("excluded","accepted") and e["block"] not in order for e in state["attempts"]),
          "formal pair must have stopped after phase4 and before any profile attempt")
    refs = {}
    result, _ = summarize(root, state, refs=refs)  # No formal CSV output.
    compare_csv(root,group,result)
    row, = result["summary"]
    check(row["timing"] and row["attribution"] is False and row["verdict"] == "input_confounded"
          and not result["levels"] and not result["eight"], "requires failed input attribution")
    with summary.open(encoding="utf-8-sig",newline="") as f:
        archived, = csv.DictReader(f)
    check(archived["pair"] == row["pair"] and archived["verdict"] == row["verdict"]
          and archived["direction_review"] == row["direction_review"] and not archived["free_limit"],
          "formal verdict mismatch")
    check(not any((root/f"paired_{group}_{k}.csv").exists() for k in ("levels","eight","steps")),
          "unexpected formal profile data")
    binding = dict(purpose=PURPOSE, group=group, formal_sha256=sha(original), summary_sha256=sha(summary),
                   script_sha256=sha(Path(__file__)), budget=state["retries"]+1)
    return state, binding, refs, result["legs"][-1]["end"]


def replay(root, group, state, out=None):
    formal, binding, refs, previous = source(root,group)
    check(state["binding"]==binding, "changed formal run or diagnostic script")
    c = load_compare(root)
    blocks = state["blocks"]
    order = schedule(formal["arms"])
    check(list(blocks)==list(order)[:len(blocks)], "diagnostic order")
    attempts = []
    for key,arms in order.items():
        entries = [x for x in state["attempts"] if x["block"]==key]
        check(len(entries)<=binding["budget"],("diagnostic retry budget",key))
        for i,entry in enumerate(entries,1):
            final = key in blocks and i==len(entries)
            check(entry["trial"]==i and entry["order"]==arms and entry["names"]==names(group,key,i,arms)
                  and (entry==blocks[key] and entry["status"]=="accepted" if final
                       else entry["status"]=="excluded" and entry.get("reason")),("diagnostic trial",key,i))
        attempts.extend(entries)
        if key not in blocks:
            break
    check(attempts==state["attempts"],"unexpected diagnostic attempts")
    result = dict(legs=[],phase=[],steps=[],levels=[],pairs=[])
    for key, block in blocks.items():
        check([e for e in state["attempts"] if e["block"]==key and e["status"]=="accepted"]==[block]
              and 1<=block["trial"]<=binding["budget"] and block["order"]==order[key]
              and block["names"]==names(group,key,block["trial"],order[key]), ("diagnostic block",key))
        for n,arm in zip(block["names"],order[key]):
            leg, _, steps = read_leg(c,root,n,arm,"sc"+arm,"profile",refs)
            check(previous<=leg["start"], ("non-serial diagnostic leg",n))
            previous = leg["end"]
            result["steps"].extend(steps)
    if out is not None:
        check(list(blocks)==list(order), "incomplete diagnostic")
        # No steady rows enter this reducer. It can only emit per-rank profile data.
        reduce_rows(formal["arms"],blocks,result,{})
        check(not result["pairs"] and len(result["steps"])==24 and len(result["levels"])==4,
              "unexpected diagnostic output")
        out.mkdir(parents=True,exist_ok=True)
        for k in ("steps","levels"):
            rows = [dict(purpose=PURPOSE,formal_group=group,**r) for r in result[k]]
            c.write_csv(out/f"diag_{group}_level0_{k}.csv",rows)
        print(PURPOSE, result["levels"])
    return formal, refs, previous


def dispatch(root,group):
    path = root/f"diag_{group}_level0.json"
    formal, binding, _, _ = source(root,group)
    verify_live(root)
    c = load_compare(root)
    state = load(path) if path.exists() else dict(binding=binding,blocks={},attempts=[])
    check(state["binding"]==binding,"wrong diagnostic registration")
    for item in state["attempts"]:
        if item["status"]=="running":
            exclude(item,"interrupted diagnostic pair")
    save(path,state)
    for key,order in schedule(formal["arms"]).items():
        if key in state["blocks"]:
            continue
        while True:
            check(not (root/"STOP").exists(),"STOP")
            _, refs, previous = replay(root,group,state)
            trial = 1+sum(e["block"]==key for e in state["attempts"])
            check(trial<=binding["budget"],("diagnostic retry budget exhausted",key))
            entry = dict(block=key,trial=trial,order=order,names=names(group,key,trial,order),status="running")
            state["attempts"].append(entry)
            save(path,state)
            try:
                for name,arm in zip(entry["names"],order):
                    check(pin_files(root,formal["arms"],formal["audit"])==formal["pins"],"changed source")
                    reason = run_leg(c,name,"sc"+arm,"profile")
                    check(pin_files(root,formal["arms"],formal["audit"])==formal["pins"],"changed source")
                    if reason:
                        break
                    leg, _, _ = read_leg(c,root,name,arm,"sc"+arm,"profile",refs)
                    check(previous<=leg["start"], ("non-serial",name))
                    previous = leg["end"]
            except Exception as exc:
                exclude(entry,str(exc))
                save(path,state)
                raise
            if reason:
                exclude(entry,reason)
                save(path,state)
                check(trial<binding["budget"],("diagnostic retry budget exhausted",key))
                time.sleep(30)
                continue
            entry["status"] = "accepted"
            state["blocks"][key] = entry
            save(path,state)
            break
    verify_live(root)
    replay(root,group,state,root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",choices=tuple(GROUPS),default="bp")
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--out",type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("dry-run","preflight","run","replay","check-only"):
        mode.add_argument("--"+flag,action="store_true")
    args = parser.parse_args()
    manifest_name(args.group)
    if args.dry_run:
        for key,order in schedule(GROUPS[args.group]).items():
            print(PURPOSE,key,*[f"{n}:sc{k}:profile" for n,k in zip(names(args.group,key,1,order),order)])
    elif args.check_only:
        import tempfile
        check(args.out is None,"no output directory for --check-only")
        with tempfile.TemporaryDirectory(prefix="diagnostic-") as tmp:
            replay(args.root,args.group,load(args.root/f"diag_{args.group}_level0.json"),Path(tmp))
            for tag in ("steps","levels"):
                name = f"diag_{args.group}_level0_{tag}.csv"
                check((args.root/name).read_bytes()==(Path(tmp)/name).read_bytes(),("CSV drift",name))
        print("Diagnostic CSV replay matches 2 tables, formal verdict unchanged")
    elif args.replay:
        check(args.out is not None and args.out.resolve()!=args.root.resolve(),
              "choose a separate replay output directory")
        replay(args.root,args.group,load(args.root/f"diag_{args.group}_level0.json"),args.out)
    else:
        check(__debug__ and args.root.resolve()==Path.cwd() and args.out is None,
              "launch with -B from original root, without -O or --out")
        if args.preflight:
            source(args.root,args.group)
            verify_live(args.root)
            print("eligible for diagnostic Level0 only")
            return
        import fcntl
        with (args.root/"batch_addr.sh").open("rb") as runner:
            fcntl.flock(runner,fcntl.LOCK_EX|fcntl.LOCK_NB)
            dispatch(args.root,args.group)


if __name__ == "__main__":
    main()
