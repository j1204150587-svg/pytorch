"""Read-only regression on archived negative and positive traces, no torch import."""
from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import verify_mem as v
from ml_demand import windows


def reject(fn, message):
    try:
        fn()
    except RuntimeError as e:
        v.expect(e.args[0] == message, "unexpected rejection", e.args)
        return
    raise RuntimeError("accepted invalid fixture", message)


def lookup(p,h):
    v.expect(v.sha(p) == h, "manifest",p)
    return {s.split(None,1)[1]:s.split()[0] for s in p.read_text(encoding="utf8").splitlines()}


def archived(root):
    sc = root/"Qwen3-MoE-Infra67-schedule"
    pr = root/"Qwen3-MoE-Infra67-private"
    epoch = root/"Qwen3-MoE-Infra67-epoch"/"evidence"
    for rel, expected in v.SOURCE.items():
        path = (pr if rel.startswith("variant-sc") or rel==v.CHECKPOINT else epoch)/rel
        v.expect(v.sha(path) == expected,"runner",rel)
    for rank in range(2):
        q = epoch/"cdb"/f"rank00{rank}"
        v.inputs(*(json.loads((q/name).read_bytes()) for name in ("runtime.json","metrics.json")),rank)
    # The archived ordinary Level2 launch has valid snapshots but the wrong mode.
    reject(lambda:v.monitor(*((epoch/("cdb"+x)).read_text(encoding="utf8",errors="replace")
                              for x in (".log",".before",".after",".devices")),"ml1b"),"launch evidence")
    files = lookup(sc/"evidence"/"checksums.sha256","958590e65806f7df9eb4631d06170efdd01cfa58d17867cb1dc8d0fc79400cc9")
    for run in ("dmem", "ddmem", "ddcache", "dd", "da"):
        for rank in range(2):
            [path] = (sc/"evidence"/run/f"rank00{rank}"/"profile").rglob("profiler_info_*.json")
            v.expect(v.sha(path) == files[path.relative_to(sc/"evidence").as_posix()], "bad profiler_info")
            info = json.loads(path.read_bytes())
            if run in ("dmem","ddmem"):
                v.config(info,rank)
            else:
                reject(lambda:v.config(info,rank),"wrong metric or level")
    schedule = lookup(sc/"evidence"/"trace.sha256","7a0b30fa0080b9b097b6bea5b4771c5fe2e7ad14b8db19d25b083a8af7fda069")
    private = lookup(pr/"refs"/"traces.sha256","1c8107d09996d635f12fd8ccde6cd68ff4dc99f9f9440b9db43b2b6b5de5e7e4")
    sets = [(sc.with_name(sc.name+"-traces.tgz"), schedule, {"dmem":"a","ddmem":"a","ddcache":"a","dd":"d","da":"a"}),
            (pr/"preview.tgz",private,{"db":"b","dp":"p","d2p":"p","d2b":"b"})]
    stats, refs = Counter(), {}
    for pack,checks,arms in sets:
        todo = {(run,rank) for run in arms for rank in (0,1)}
        traces = {("ddmem",0),("dmem",1)} if "dmem" in arms else {("dp",0),("db",1)}
        pending = {}
        with tarfile.open(pack,"r|gz",bufsize=1<<20) as tf:
            for m in tf:
                path = m.name.split("/")
                if len(path)<3 or path[0] not in arms or path[1] not in ("rank000","rank001"):
                    continue
                run, rank = path[0],int(path[1][-1])
                key = run, rank
                if path[-1] == "trace_view.json" and key in traces:
                    raw = tf.extractfile(m).read()
                    v.expect(v.digest(raw) == checks[m.name],m.name)
                    v.trace_check(raw,pending.pop(key))
                    del raw
                    traces.remove(key)
                    stats["trace_csv_verified"] += 1
                if path[-1] == "kernel_details.csv":
                    todo.remove(key)
                    raw = tf.extractfile(m).read()
                    v.expect(v.digest(raw) == checks[m.name],m.name)
                    g = v.groups(raw,rank+6)
                    del raw
                    if key in traces:
                        pending[key] = g
                    for step,r in sorted(g.items()):
                        if run in ("ddmem","ddcache"):
                            reject(lambda:v.lanes(r,"b",rank+6,step),"missing GMM replay")
                            stats[run+"_false_B_rejected"] += 1
                        if run in ("db","d2b"):
                            reject(lambda:v.lanes(r,"p",rank+6,step),"unexpected auxiliary streams")
                            stats["B_as_P_rejected"] += 1
                        if run in ("dp","d2p"):
                            reject(lambda:v.lanes(r,"b",rank+6,step),"unexpected auxiliary streams")
                            stats["P_as_B_rejected"] += 1
                        meta, moves = v.lanes(r,arms[run],rank+6,step)
                        v.expect(len(list(windows(r,arms[run]))) == 616, "AIV windows")
                        fingerprint = meta["inventory_sha256"]
                        v.expect(refs.setdefault((rank,step),fingerprint) == fingerprint,"different inventory",run,rank,step)
                        stats["arm_" + arms[run] + "_structure"] += 1
                        if run in ("dmem","ddmem"):
                            row = v.measured(r,moves)
                            counts = v.scenario(r,arms[run],v.traffic)
                            v.expect(not counts["aic_below_count"] and not counts["aiv_below_count"],"workload changed")
                            v.expect(row["replay_gmm_gm_to_l1"]==0,"unexpected auxiliary load")
                            stats["PMU_single_stream"] += 1
                    del g
                if not todo and not traces:
                    break
        v.expect(not todo and not traces and not pending, "incomplete archive")
    pin = "dc71b6b88a35e653d45d1b2f2b767ddb565a5156f836d0186d9b3f34f9c4bda0"
    archive = v.trace_archive(pr/"preview.tgz", ["db","dp"], pin)
    members = [(name,v.digest(blob)) for name,blob in archive]
    selected = [(n,h) for n,h in sorted(private.items()) if n.split("/")[0] in ("db","dp")
                and n.endswith(("kernel_details.csv","trace_view.json"))]
    v.expect(members == selected,"trace archive members")
    stats["archive_members"] = len(members)
    print(json.dumps(stats,sort_keys=True,indent=2))
    print("MEMLINK_HISTORY_OK (offline only)")


if __name__=="__main__":
    archived(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE.parents[1])
