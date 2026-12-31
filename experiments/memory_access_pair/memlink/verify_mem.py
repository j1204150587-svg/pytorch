"""Offline or on-host checks of 3+3 MemoryAccess probes. Never produces a training verdict."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ml_front import (CHECKPOINT, CKPT, HOOK, METRIC, PTA, ROOT_ELF, ROOT_HOOK, RUNS, TRAIN,
                      expect, flags, module_flags, sha)
from ml_demand import MATS, scenario

VERSION = "2.10.0.post6+git38e483e.hstu5.default1"
SOURCE = {CHECKPOINT: CKPT, ROOT_HOOK: HOOK, "workload/train.py": TRAIN,
          "run.sh": "b80f7fc5a035a9172865dad6a0692e3b68882d377d9cef58b356d37db57927a7",
          "launch.sh": "6ddcac81a6bc4010533ac63ceaf620a8cc02c5b2d1a1a6631bb7ee16c84e0969",
          "batch_addr.sh": "8bfd0e08e5c4d355c73e639dc81d92ea5f89176cb7a148c40cca24d147132b58",
          "wait_idle.sh": "18c413b5a41b95d6a2e27edb4d386f70b73e1ae74135a3046e75574792198d33",
          "affinity.sh": "2f6ab5d28d74dea8cfa74d07bca18944f52e9ab3b2abdc7366d514c440c4218c",
          "frozen.sha256": "9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420",
          "variant-sca.sh": "a1b89aeaa493e8832a5222ac9a5976a4056e4c7615f1d47f906f83f7d91a1fa5",
          "variant-scb.sh": "b25a5250b4a837e1680712867e63359926988d1976ff364ee06e8502a4a3faa3",
          "variant-scp.sh": "3716696e0f9dac180caea066b0669e7335f625960de0352905b894b9de75c960"}
ASSET = ("memlink/sitecustomize.py", "memlink/ml_front.py", "memlink/verify_mem.py", "memlink/ml_demand.py",
         "memlink/sample.sh", "variant-mla.sh", "variant-mlb.sh", "variant-mlp.sh")
PTA_KEYS = ("NPU_EXPERIMENT_GUARDED_D2D", "NPU_EXPERIMENT_D2D_RECORD_SRC",
            "TORCH_NPU_QUEUE_NOTIFY_FULL_ONLY", "NPU_DYNAMIC_REBASE_FORWARD", "NPU_DYNAMIC_REBASE_INDICES")
SHAPES = ([(18455,4534), (18487,4574), (18602,4566)], [(18541,4495), (18494,4667), (18552,4628)])
FIELDS = ("Name", "Type", "Accelerator Core", "Block Num", "Mix Block Num",
          "Input Shapes", "Input Data Types", "Input Formats", "Output Shapes", "Output Data Types", "Output Formats")
PATHS = ("aic_GM_to_L1", "aic_L0C_to_GM", "aiv_GM_to_UB", "aiv_UB_to_GM")
N = 1504745640
STAGE = "aclnnInplaceCopy_TensorMoveAiCore_TensorMove"
NS = lambda x: round(Decimal(str(x)) * 1000)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def table(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def manifest(d):
    return "".join(f"{v}  {k}\n" for k,v in sorted(d.items())).encode()


def stamp(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def config(info, rank):
    common, exp = (info["config"][k] for k in ("common_config", "experimental_config"))
    expect(info["rank_id"] == str(rank) and info["cann_version"] == "9.1.0"
           and info["torch_npu_version"] == VERSION, "profiler rank/version", rank)
    expect(exp["_profiler_level"] == "Level2" and exp["_aic_metrics"] == METRIC,
           "wrong metric or level", rank)
    expected = {"wait":3, "active":3, "warmup":0, "repeat":1, "skip_first":0, "skip_first_wait":0}
    expect(common["schedule"] == expected and set(common["activities"]) ==
           {"ProfilerActivity.CPU", "ProfilerActivity.NPU"}, "profiler schedule")
    expect(all(common[k] is False for k in ("profile_memory","with_stack","record_shapes","with_flops","with_modules")),
           "unexpected observers")


def csvrows(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))


def groups(raw, device):
    result = defaultdict(list)
    for r in csvrows(raw):
        if not r["Name"].startswith("hcom_"):
            expect(int(r["Device_id"]) == device, "kernel device")
            result[int(r["Step Id"])+1].append(r)
    expect(sorted(result) == [4,5,6], "missing sampled steps")
    return result


def lanes(rows, arm, device, step):
    expect(arm in ("a", "b", "p", "d"), "arm")  # d is reserved for a historical D-only fixture
    streams = defaultdict(list)
    for row in rows:
        streams[int(row["Stream ID"])].append(row)
    gmm = Counter(int(r["Stream ID"]) for r in rows if r["Type"] == "GroupedMatmul")
    expect(sum(gmm.values()) == 224, "GMM count", gmm)
    side = [s for s in gmm if s != 47]
    if arm == "a":
        expect(gmm == {47:224}, "unexpected GMM stream", gmm)
    else:
        expect(len(side) == 1 and gmm[47] == 168 and gmm[side[0]] == 56, "missing GMM replay", gmm)
        expect(len(streams[side[0]]) == 2688, "replay kernel count")
    rest = [s for s in streams if s != 47 and s not in side]
    expect(len(rest) == (arm == "p"), "unexpected auxiliary streams", rest)
    if rest:
        ordered = sorted(streams[rest[0]], key=lambda r: NS(r["Start Time(us)"]))
        expect([r["Type"] for r in ordered] == ["Range","ScatterElements"]*28
               and all(r["Output Shapes"] == '"163840"' for r in ordered), "PRIVATE pattern")
    stage = int(arm in ("b","p") and device == 7)
    main = sorted(streams[47], key=lambda r: NS(r["Start Time(us)"]))
    [adam] = [i for i,r in enumerate(main) if r["Name"] == "ApplyAdamW1"]
    moves = [r for r in rows if r["Name"] == STAGE and r["Input Shapes"] == r["Output Shapes"] == f'"{N}"'
             and r["Input Data Types"] == r["Output Data Types"] == "DT_BF16"
             and r["Input Formats"] == r["Output Formats"] == "ND"]
    expect(len(moves) == stage and (not stage or main[adam+2] is moves[0]), "staging after Cast", device)
    expected = ["Cast"] + ["TensorMove"] * stage + ["ZerosLike"] * 2
    expect([r["Type"] for r in main[adam+1:adam+1+len(expected)]] == expected, "update sequence")
    expect(len(rows) == 12602 + (step == 4) + stage, "kernel count", len(rows))
    # Compare the multiset, never reconstruct submission order from device time.
    inv = sorted(tuple(r[k] for k in FIELDS) for r in rows if not moves or r is not moves[0])
    return dict(kernels=len(rows), gmm_main=gmm[47], gmm_replay=sum(gmm[s] for s in side),
                replay_stream=side[0] if side else "", private_stream=rest[0] if rest else "",
                private_kernels=len(streams[rest[0]]) if rest else 0, staged=stage,
                inventory_sha256=stamp(inv)), moves


def traffic(r, key):
    x = r[key + "_datas(KB)"]
    if x == "N/A" and r["Accelerator Core"] == "AI_CPU":
        return 0
    val = Decimal(x) * 1024
    expect(val.is_finite() and val >= 0 and val == int(val), "invalid counter", key, x)
    return int(val)


def measured(rows, moves):
    total = Counter()
    peak = 0
    for r in rows:
        loads = {k:traffic(r,k) for k in PATHS}
        total.update(loads)
        b = loads[PATHS[0]]
        if r["Type"] in MATS:
            expect(b > 0 and r["Input Data Types"].startswith("DT_BF16;DT_BF16"), "missing matrix load", r["Type"])
            peak = max(peak,b/(33000*float(r["Duration(us)"])))
            total["matrix_tasks"] += 1
            if r["Type"] == "GroupedMatmul":
                total["gmm_gm_to_l1"] += b
                if r["Stream ID"] != "47":
                    total["replay_gmm_gm_to_l1"] += b
        else:
            expect(not b, "unexpected AIC GM to L1 task", r["Name"])
        if moves and moves[0] is r:
            total["stage_read"] += loads["aiv_GM_to_UB"]
            total["stage_write"] += loads["aiv_UB_to_GM"]
    expect(total["matrix_tasks"] == 1051 and all(total[k] > 0 for k in PATHS), "incomplete PMU", total)
    return dict(**{k:total[k] for k in (*PATHS,"matrix_tasks","gmm_gm_to_l1","replay_gmm_gm_to_l1",
                                       "stage_read","stage_write")}, peak_B_per_core_cycle=peak)


def trace_check(raw, data):
    ev = json.loads(raw)
    if isinstance(ev,dict):
        ev = ev["traceEvents"]
    pid = {r["pid"]:r["args"]["name"] for r in ev if r.get("name") == "process_name"}
    hw, steps = {}, []
    for r in ev:
        if r.get("ph") != "X":
            continue
        if r["name"].startswith("ProfilerStep#"):
            steps.append(int(r["name"].split("#")[1])+1)
        if pid.get(r["pid"]) != "Ascend Hardware":
            continue
        args = r["args"]
        if args["Task Type"].startswith(("AI_", "MIX_", "KERNEL")):
            key = NS(r["ts"]), int(args.get("stream id",r["tid"])), int(args.get("Task Id",args.get("task id",-1)))
            expect(key not in hw,"duplicate trace task",key)
            hw[key] = (r["name"], NS(r["dur"]))
    expect(sorted(steps) == [4,5,6], "trace steps")
    for rows in data.values():
        for r in rows:
            key = NS(r["Start Time(us)"]), int(r["Stream ID"]), int(r["Task ID"])
            name, duration = hw.pop(key)
            expect(name == r["Name"] and abs(duration - NS(r["Duration(us)"])) <= 1, "trace mismatch", key)
    expect(not hw, "hardware tasks without CSV row", len(hw))


def inputs(runtime, metrics, rank):
    rt, m = runtime, metrics
    settings = {k:"0" for k in PTA_KEYS}
    settings.update(TASK_QUEUE_ENABLE="1", PER_STREAM_QUEUE="0", NPU_DYNAMIC_REBASE_COUNT="0",
                    TORCH_NPU_QUEUE_WAKE_AUDIT="0")
    expect(rt["switches"] == settings and list(rt["libtorch_npu"].values()) == [PTA]
           and rt["torch_npu_file"].endswith("/addr_pkg/torch_npu/__init__.py"), "PTA and switches")
    fixed = {"encoder_layers":28,"encoder_trainable_parameters":2995716096,"encoder_active_parameters":617545728,
             "num_experts":32,"top_k":5,"expert_parallel_size":1,"rank":rank,"world_size":2,"seed":1234,
             "batch_size_per_rank":1024,"warmup_steps":3,"checkpoint_layers":True,"profiled":True,
             "audit_updates":False,"audited_losses":False,"torch":"2.10.0+cpu","torch_npu":VERSION,
             "deepspeed":"0.19.3","transformers":"5.19.0","dense_base_optimizer":"FusedAdam",
             "dense_optimizer":"BF16_Optimizer","device":f"npu:{rank}","lookup_shards_per_rank":128}
    expect(all(rt[k] == v for k,v in fixed.items()), "runtime mismatch", rank)
    expect(m["profiled"] and m["steps"] == 3 and m["global_steps"] == 6 and m["skipped_steps"] == 0
           and math.isfinite(m["last_loss"]), "training result")
    rows = [{"samples":1024,"history_tokens":t,"candidates":c} for t,c in SHAPES[rank]]
    expect(m["step_shapes"] == rows and m["totals"] == dict(sumdict(rows)), "shape/seed mismatch")


def sumdict(rows):
    agg = Counter()
    for row in rows:
        agg.update(row)
    return agg


def monitor(log, before, after, dev, leg):
    for snapshot in (before,after):
        expect(snapshot.count("No process in device") == 2 and "DEVICE_BUSY" not in snapshot, "busy card", leg)
        for chip in (0,1):
            expect(re.search(rf"^\s*3\s+{chip}\s+{chip+6}\s+{chip+6}\s+Ascend910",snapshot,re.M), "bad mapping", leg)
    ids = set(re.findall(r"Process id:\s*(\d+)",dev))
    procs = re.findall(r"^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\S+)",dev,re.M)
    parents = {pid for pid,_,cmd in procs if cmd in ("pt_elastic","torchrun")}
    workers = {pid for pid,p,cmd in procs if p in parents and cmd.startswith("python")}
    expect(ids == workers and len(workers) == 2 and "sampling failed" not in dev, "device occupancy")
    arm = leg[-1]
    for item in ("POLICY default default 0 6,7", f"variant ml{arm} 00000 mode probe",
                 "MULTI_STREAM_MEMORY_REUSE=1", "242,248,252-255,257,259", "262,263,265,268-270,275,276",
                 "--warmup-steps 3 --measure-steps 3 --seed 1234", "--checkpoint-layers --profile",
                 CKPT + "  ", PTA + "  " + ROOT_ELF):
        expect(item in log, "launch evidence", leg, item)
    expect(not any(k in log for k in ("NPU_STAGE_HIT ", "NPU_CKPT_SIDE {", "QMOE_OBSERVER ")),
           "unwanted diagnostic")


def sources(root, preflight):
    used = {}
    for path, checksum in SOURCE.items():
        used[path] = sha(root / path)
        expect(used[path] == checksum, "runner source", path)
    for path in ASSET:
        used[path] = sha(root/path)
    if preflight:
        expect(sha(root/ROOT_ELF) == PTA, "PTA")
        expect(not (root/"STOP").exists() and not (root/"watch.done").exists(), "stopped")
    return used


def trace_archive(path, wanted, checksum):
    """Read only selected members of a sorted pack_private-style traces archive."""
    expect(sha(path) == checksum, "trace archive SHA-256")
    names = set(wanted)
    seen = set()
    with tarfile.open(path,"r|gz",bufsize=1 << 20) as tf:
        for item in tf:
            name = item.name.removeprefix("./")
            p = name.split("/")
            if p[0] not in names or p[-1] not in ("kernel_details.csv","trace_view.json"):
                continue
            expect(item.isfile() and name not in seen and ".." not in p, "non-regular or duplicate member", name)
            seen.add(name)
            yield name, tf.extractfile(item).read()


def inspect(root, leg, files, archive=None):
    arm = leg[-1]

    def read(rel):
        path = root / rel
        expect(not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(root), "input path", rel)
        raw = path.read_bytes()
        files[path.relative_to(root).as_posix()] = digest(raw)
        return raw

    def readtext(suffix):
        return read(leg + suffix).decode("utf8",errors="replace")

    expect(readtext(".exit").strip() == "0","training failed",leg)
    monitor(*(readtext(x) for x in (".log",".before",".after",".devices")), leg)
    out = []
    for rank in (0,1):
        folder = root / leg / f"rank{rank:03d}"
        device = rank + 6
        rt,m = (json.loads(read(folder/n)) for n in ("runtime.json","metrics.json"))
        inputs(rt,m,rank)
        for name,h in [("deepspeed.json","1bd4ee131ef2cdd63cd460891bfa63e3913a772129234a4ae84a932a765b18ed"),
                       ("moe_config.json","5db9a19e86c7a76dc9c831dffd10fb804c29e9109ef671afd09e6482e22eae23")]:
            expect(digest(read(folder/name)) == h, "model or DS config", name)
        proof = json.loads(read(folder/"memlink.json"))
        expected = {"run":leg,"rank":rank,"arm":arm,"calls":1,"mode":"probe","metric":METRIC,"level":"Level2",
                    "flags":flags(arm),"module_flags":module_flags(arm),"checkpoint":CHECKPOINT,
                    "checkpoint_sha256":CKPT,"loader_sha256":HOOK,"site_sha256":files["memlink/sitecustomize.py"],
                    "front_sha256":files["memlink/ml_front.py"]}
        expect(proof == expected, "bootstrap not verified",leg,rank)
        [prof] = (folder/"profile").rglob("profiler_info_*.json")
        expect(prof.name == f"profiler_info_{rank}.json", "profiler rank")
        config(json.loads(read(prof)),rank)
        def profile(name):
            if archive is not None and name in ("kernel_details.csv","trace_view.json"):
                wanted = (prof.parent/"ASCEND_PROFILER_OUTPUT"/name).relative_to(root).as_posix()
                member,blob = next(archive)
                expect(member == wanted, "unexpected trace member/order", member, wanted)
                files[member] = digest(blob)
                return blob
            [p] = (folder/"profile").rglob(name)
            expect(p.parent == prof.parent/"ASCEND_PROFILER_OUTPUT","wrong profile",p)
            return read(p)
        step_rows = list(csvrows(profile("step_trace_time.csv")))
        expect([(int(s["Device_id"]),int(s["Step"])+1) for s in step_rows] == [(device,j) for j in (4,5,6)],
               "step times")
        data = groups(profile("kernel_details.csv"), device)
        trace_check(profile("trace_view.json"),data)
        for j in (4,5,6):
            r = data[j]
            meta, moves = lanes(r,arm,device,j)
            out.append(dict(leg=leg,device=device,step=j,**meta,**measured(r,moves),**scenario(r,arm,traffic)))
        del data
    return out


def pairs(rows, names):
    idx = {(r["leg"],r["device"],r["step"]):r for r in rows}
    for device in (6,7):
        for step in (4,5,6):
            samples = [idx[leg,device,step] for leg in names]
            expect(len({r["inventory_sha256"] for r in samples}) == 1, "kernel inventory change",device,step)
    result = []
    for left,right in ((names[0],names[1]),(names[3],names[2])):
        for device in (6,7):
            for field in (*PATHS,"gmm_gm_to_l1","replay_gmm_gm_to_l1","stage_read","stage_write",
                          "aic_selected_bytes","aiv_selected_bytes"):
                x,y = [mean(idx[leg,device,j][field] for j in (4,5,6)) for leg in (left,right)]
                result.append(dict(device=device,before=left,after=right,metric=field,
                                   before_bytes=x,after_bytes=y,delta_bytes=y-x))
    return result


def compare(root, group, leg, output, check, traces=None, checksum=None):
    if leg:
        expect(leg in RUNS[group], "wrong leg", leg)
    files = sources(root,False)
    names = RUNS[group]
    chosen = [leg] if leg else names
    archive = trace_archive(traces,chosen,checksum) if traces else None
    records = [r for name in sorted(chosen) for r in inspect(root,name,files,archive)]
    expect(archive is None or next(archive,None) is None,"extra trace member")
    records.sort(key=lambda r:(names.index(r["leg"]),r["device"],r["step"]))
    for r in records:
        print("MEMLINK_STEP",r["leg"],r["device"],r["step"],r["gmm_replay"],r["private_kernels"],
              r["staged"],r["aic_GM_to_L1"])
    if leg:
        return
    products = {"inputs.sha256":manifest(files), "steps.csv":table(records),
                "pairs.csv":table(pairs(records,names))}
    products["memlink.sha256"] = manifest({k:digest(v) for k,v in products.items()})
    if not check:
        output.mkdir(parents=True,exist_ok=False)
    for name,blob in products.items():
        if check:
            expect((output/name).read_bytes() == blob,"replay mismatch",name)
        else:
            (output/name).write_bytes(blob)
    print("MEMLINK_DIAGNOSTIC_OK",group,len(records),len(files),digest(products["memlink.sha256"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group",choices=RUNS)
    ap.add_argument("--root",type=Path,default=HERE.parent)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--traces",type=Path)
    ap.add_argument("--traces-sha256")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--leg")
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--preflight",action="store_true")
    args = ap.parse_args()
    expect(bool(args.traces) == bool(args.traces_sha256), "supply both archive and SHA-256")
    root = args.root.resolve()
    if args.preflight:
        sources(root,True)
        for leg in RUNS[args.group]:
            expect(not (root/leg).exists() and not list(root.glob(leg+".*")), "would overwrite",leg)
        print("MEMLINK_PREFLIGHT_OK",args.group)
    else:
        compare(root,args.group,args.leg,args.out or root/"memlink"/args.group,args.check,
                args.traces,args.traces_sha256)
