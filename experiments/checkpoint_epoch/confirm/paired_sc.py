"""Run one frozen schedule from the safety-patched epoch directory. No device access with --dry-run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from paired_summary_sc import (GROUPS, audit_name, require_prior, STAGES, assess, host_health, check, leg_names, load, load_compare, manifest_name,
                               pin_files, plan, read_leg, summarize, verify_live)


def save(path, data):
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf8", newline="") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def exclude(entry, reason):
    entry.update(status="excluded", reason=reason)
    for name in entry["names"]:
        d = Path(name)
        if d.is_dir() and not (d/"exclude.json").exists():
            save(d/"exclude.json", entry)
    print("Excluded", entry["block"], entry["names"], reason, flush=True)


def run_leg(c, name, variant, mode):
    check(not Path("STOP").exists(), "STOP")
    check(not Path(name).exists() and not any(Path(".").glob(name+".*")), ("refusing overwrite", name))
    print("Starting", name, variant, mode, time.strftime("%Y-%m-%dT%H:%M:%S%z"), flush=True)
    rc = subprocess.run(["bash", "batch_addr.sh", f"{name}:{variant}:{mode}"]).returncode
    status = Path(name+".exit")
    success = status.is_file() and status.read_text().strip() == "0"
    if mode == "profile" and success:
        # Return tmpfs page ownership to the host after each individual run,
        # before opening another trainer, including on a failed device check.
        subprocess.run([sys.executable, "-B", "store_profiles_addr.py", name], check=True)
    devices = Path(name+".devices")
    if devices.exists():
        info = c.device_summary(devices)
        if info["external_pids_sampled"]:
            return "external device process"
        if success and not info["sampling_complete"]:
            return "incomplete device sampling"
    if success and any("DEVICE_BUSY" in file.read_text(encoding="utf8", errors="replace")
                       for file in (Path(name+".before"), Path(name+".after"))):
        return "external process on device boundary"
    if rc in (40, 41, 42) and not devices.exists():
        return "not admitted"
    check(rc == 0 and success, ("batch failed, inspect before resuming", name, rc))
    if mode == "profile":
        for i,rank in enumerate(c.RANKS):
            for filename in ("step_trace_time.csv", "trace_view.json", "kernel_details.csv",
                             f"profiler_info_{i}.json"):
                files = list((Path(name)/rank).rglob(filename))
                if len(files) != 1 or not files[0].stat().st_size:
                    return f"incomplete profile {rank}/{filename}"
    return None


def phase(key):
    return "aa" if "_" in key else key[:-1]


def upto(stage):
    return len(STAGES)-1 if stage=="all" else STAGES.index(stage)


def dispatch(group,arms,audit,stage,retries):
    root = Path(".")
    path = Path(manifest_name(group))
    spec = plan(arms)
    check(GROUPS[group]==arms and retries==2, "unexpected group or budget")
    pins = pin_files(root,arms,audit)
    verify_live(root)
    check((root/"health.csv").is_file() and not (root/"watch.done").exists(),"start the original watch.py first")
    c = load_compare(root)
    if path.exists():
        state = load(path)
        check(state["group"]==group and state["arms"]==arms and state["pins"]==pins and state["audit"]==audit
              and state["retries"]==retries,"registration or retry budget changed")
        for entry in state["attempts"]:
            if entry["status"]=="running":
                exclude(entry,"previous process interrupted")
    else:
        state = dict(group=group,arms=arms,audit=audit,pins=pins,blocks={},attempts=[],retries=retries)
    save(path,state)
    blocks = state["blocks"]
    ref = {}
    existing,baseline = summarize(root,state,root,ref)
    for key,(mode,order) in spec.items():
        if STAGES.index(phase(key))>upto(stage):
            break
        if key in blocks:
            continue
        if key in ("phase1","profile1"):
            existing,baseline = summarize(root,state,root)
            if not any(r["timing"] and (key=="phase1" or r["attribution"]) for r in existing["summary"]):
                print("STOP BEFORE",key,"no eligible contrast; retain all prior data",flush=True)
                verify_live(root)
                return
        while True:
            check(not Path("STOP").exists(),"STOP")
            check(not Path("watch.done").exists(), "watcher stopped")
            trial = 1+sum(x["block"]==key for x in state["attempts"])
            check(trial<=1+retries,("retries exhausted",key))
            names = leg_names(group,key,trial,order)
            entry = dict(block=key,trial=trial,names=names,order=order,status="running")
            state["attempts"].append(entry)
            save(path,state)
            values = []
            trial_ref = ref.copy()
            try:
                for name,label in zip(names,order):
                    variant = "sc"+label
                    check(pin_files(root,arms,audit)==pins,"source changed before leg")
                    reason = run_leg(c,name,variant,mode)
                    check(pin_files(root,arms,audit)==pins,"source changed during leg")
                    if reason:
                        break
                    leg,_,_ = read_leg(c,root,name,label,variant,mode,trial_ref)
                    values.append(leg)
                    print("Measured",name,"ms",leg["ms"],flush=True)
                else:
                    reason = assess(key,mode,values,baseline)
                    if mode!="profile":
                        anchors,windows,issue = host_health(root,names)
                        entry.update(end_mtime=anchors)
                        if issue:
                            entry["health_failure"] = issue
                            reason = issue if not reason else reason+" | "+issue
                        print("Host windows",key,len(windows),issue or "ok",flush=True)
            except Exception as exc:
                exclude(entry,str(exc))
                save(path,state)
                raise
            if reason:
                exclude(entry,reason)
                save(path,state)
                check(trial<=retries,("retries exhausted",key))
                time.sleep(30)
                continue
            ref = trial_ref
            if "_" in key:
                baseline.setdefault((mode,order[0]),[]).extend(values)
            entry["status"] = "accepted"
            blocks[key] = entry
            save(path,state)
            print("Accepted",key,names,flush=True)
            break
    verify_live(root)
    summarize(root,state,root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=tuple(GROUPS))
    parser.add_argument("--stage",choices=(*STAGES,"all"),required=True,
                        help="run through this stage, reusing accepted blocks in the same manifest")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--preflight",action="store_true",help="inspect frozen files, audit and ELF only")
    args = parser.parse_args()
    group = args.group
    arms = GROUPS[group]
    manifest_name(group)
    spec = plan(arms)
    check(not (args.dry_run and args.preflight),"invalid arguments")
    if args.dry_run:
        total = 0
        for key,(mode,order) in spec.items():
            if STAGES.index(phase(key))<=upto(args.stage):
                print(key,*[f"{n}:sc{k}:{mode}" for n,k in zip(leg_names(group,key,1,order),order)])
                total += len(order)
        print("scheduled legs before exclusions or early stop",total)
        return
    check(__debug__,"run without -O")
    subprocess.run([sys.executable,"-B","confirm/short.py","--check"],check=True)
    if args.preflight:
        pins = pin_files(Path("."),arms,audit_name(arms))
        if group!="bs":
            require_prior(Path("."),group)
        verify_live(Path("."))
        print("OK",len(pins),"files")
        return
    import fcntl
    with Path("batch_addr.sh").open("rb") as runner:
        fcntl.flock(runner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatch(group,arms,audit_name(arms),args.stage,2)


if __name__=="__main__":
    main()
