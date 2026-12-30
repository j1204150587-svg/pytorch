"""Read-only checks shared by Q67 demand numerical and Level2 validation."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ELF = "d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75"
LIB = "addr_pkg/torch_npu/lib/libtorch_npu.so"
CKPT = "overlay/checkpoint_demand.py"
FROZEN = {
    "run.sh":"b80f7fc5a035a9172865dad6a0692e3b68882d377d9cef58b356d37db57927a7",
    "launch.sh":"6ddcac81a6bc4010533ac63ceaf620a8cc02c5b2d1a1a6631bb7ee16c84e0969",
    "frozen.sha256":"9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420",
    "overlay/sitecustomize.py":"4ad5c8a4a7753aa3f69f8b55df83557879e3c25b65b8c81dc507ce97be0fdf4e",
    "verify.py":"f4fe092b18fb27830859c084bf227ae2e00503c6f302ceb4ef08f057544e8f91",
}
BITS = "NPU_EXPERIMENT_GUARDED_D2D NPU_EXPERIMENT_D2D_RECORD_SRC TORCH_NPU_QUEUE_NOTIFY_FULL_ONLY NPU_DYNAMIC_REBASE_FORWARD NPU_DYNAMIC_REBASE_INDICES"
FLAGS = dict.fromkeys(BITS.split(),"0")
FLAGS.update(TASK_QUEUE_ENABLE="1", PER_STREAM_QUEUE="0", NPU_DYNAMIC_REBASE_COUNT="0",
             TORCH_NPU_QUEUE_WAKE_AUDIT="0")
# D = guarded side replay, R = read-only staging, I = forward integer branch.
ARMS = {"a":(0,0,0),"b":(1,1,0),"c":(1,1,1),"e":(1,1,1)}


def reuse(k):
    return int(k in ("c","e"))


def demand(k):
    return int(k=="e")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20),b""):
            h.update(block)
    return h.hexdigest()


def read(file):
    return file.read_text(encoding="utf8",errors="replace")


def load(file):
    return json.loads(file.read_bytes())


def save(file, rows):
    check(rows,file)
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def manifest(root):
    # The archived ELF can be omitted. Its pinned digest, launch log and
    # both ranks' runtime mappings must still match the original v4 build.
    hashes = {}
    for line in read(root/"dm.sha256").splitlines():
        part = re.fullmatch(r"([0-9a-f]{64})  (.+)",line)
        check(part,("invalid dm.sha256 line",line))
        digest,path = part.groups()
        path = path.removeprefix("./")
        check(path not in hashes,("duplicate dm.sha256 entry",path))
        hashes[path] = digest
    check(hashes.get(LIB)==ELF,"missing v4 ELF digest or wrong build")
    if (root/LIB).is_file():
        check(sha(root/LIB)==ELF,"private v4 ELF mismatch")
    for file in [CKPT,*(f"variant-dm{k}.sh" for k in ARMS)]:
        check(hashes.get(file)==sha(root/file),("dm.sha256 mismatch",file))
    for file,digest in FROZEN.items():
        check(file not in hashes or hashes[file]==digest,("unexpected runner digest",file))
    return hashes


def setup(root, level2=False):
    manifest(root)
    for p,h in FROZEN.items():
        check(sha(root/p)==h,("runner drift",p))
    if level2:
        for p,h in {
            "trace_stats.py":"12c238c6fd59006a7e71d492990eaeda69796ef86ed3c83800ecac1466adbd02",
            "obs/sitecustomize.py":"566f5394fc327aaefd32e68525cd9bc76d1aea818cfbe20272ccd0851a6c01e5",
            "obs/observe.py":"7787064f26d8e7272ed2136daea7d2d5adfb844c588faa188236bdda04d6c7f8",
        }.items():
            check(sha(root/p)==h,("Level2 source drift",p))
    sys.path.insert(0,str(root.resolve()))
    import verify
    check(Path(verify.__file__).resolve()==(root/"verify.py").resolve(),"verify.py module")
    return verify


def code(name):
    check(re.fullmatch(r"[vd][abce]\d*",name),name)
    return name[1]


def train(root, name, level2, refs):
    import verify
    p = root/name
    k = code(name)
    d,r,i = ARMS[k]
    mode = "level2" if level2 else "audit"
    audit = int(not level2)
    check(name[0]==("d" if level2 else "v") and read(root/f"{name}.exit").strip()=="0" and
          not (p/"exclude.json").exists() and not (root/f"{name}.exclude").exists(),name)
    times = []
    for suffix in ("before","after"):
        body = read(root/f"{name}.{suffix}")
        check(body.count("No process in device")==2 and "DEVICE_BUSY" not in body and
              all(re.search(fr"(?m)^\s*3\s+{j}\s+{6+j}\s+{6+j}\b",body) for j in (0,1)), (name,suffix))
        times.append(body.splitlines()[0])
    check(times[0]<=times[1],(name,times))
    monitor = verify.device_summary(root/f"{name}.devices")
    check(monitor["sampling_complete"] and not monitor["external_pids_sampled"],(name,monitor))
    log = read(root/f"{name}.log")
    lines = log.splitlines()
    variant = f"variant-dm{k}.sh"
    for marker in (f"variant dm{k} 00000 mode {mode}", f"ADDR_CONF INPUT {r} AUDIT {audit}",
                   f"EVENT_REUSE {reuse(k)} PROGRESS 0", f"DEMAND {demand(k)}",
                   f"CHECKPOINT_SIDE {d} AUDIT {audit} INTEGRAL {i}", "POLICY default default 0 6,7",
                   f"settings variant=dm{k} TASK_QUEUE_ENABLE=1 MULTI_STREAM_MEMORY_REUSE=1",f"{ELF}  {LIB}"):
        check(lines.count(marker)==1,(name,marker))
    for stem in ("variant ","CHECKPOINT_SIDE ","EVENT_REUSE ","DEMAND ","ADDR_CONF ","POLICY "):
        check(sum(s.startswith(stem) for s in lines)==1,(name,stem))
    for mask in ("242,248,252-255,257,259","262,263,265,268-270,275,276"):
        check(mask in log,(name,mask))
    for file in (variant, CKPT, "overlay/sitecustomize.py","run.sh","launch.sh"):
        h = sha(root/file)
        check(re.search(r"^"+h+r"  (?:/[^ \r\n]*/)?"+re.escape(file)+r"$",log,re.M),(name,file))
    for line in read(root/"frozen.sha256").splitlines():
        h,file = line.split("  ",1)
        check(f"{file}: OK" in lines,(name,file))
        if file.startswith("workload/"):
            check(f"{h}  {file}" in lines,(name,file))
    if level2:
        check("NPU_STAGE_HIT " not in log and "NPU_CKPT_SIDE " not in log,(name,"diagnostics on"))
    check("QMOE_OBSERVER " not in log,(name,"phase observer"))
    for rank in (0,1):
        folder = p/f"rank00{rank}"
        rt,mt,ds = [load(folder/f"{fn}.json") for fn in ("runtime","metrics","deepspeed")]
        check(rt["torch_npu_file"].endswith("/addr_pkg/torch_npu/__init__.py") and
              list(rt["libtorch_npu"].values())==[ELF] and next(iter(rt["libtorch_npu"])).endswith("/"+LIB),
              (name,rank,"ELF"))
        check(rt["switches"]==FLAGS and rt["seed"]==1234 and rt["batch_size_per_rank"]==1024
              and rt["rank"]==rank and rt["world_size"]==2 and rt["device"]==f"npu:{rank}"
              and rt["torch"]=="2.10.0+cpu" and rt["checkpoint_layers"] and rt["expert_parallel_size"]==1
              and rt["encoder_trainable_parameters"]==2995716096 and rt["num_experts"]==32 and rt["top_k"]==5
              and rt["deepspeed"]=="0.19.3" and rt["dense_base_optimizer"]=="FusedAdam"
              and ds["zero_optimization"]["stage"]==1 and ds["bf16"]["enabled"],folder)
        check(rt["audit_updates"]==rt["audited_losses"]==bool(audit) and rt["profiled"]==mt["profiled"]==level2
              and rt["warmup_steps"]==2+int(level2) and mt["global_steps"]==rt["warmup_steps"]+3
              and mt["steps"]==3 and mt["skipped_steps"]==0 and math.isfinite(mt["last_loss"])
              and 0<mt["synchronized_seconds"]<math.inf,folder)
        check(len(mt["step_shapes"])==3 and all(x["samples"]==1024 for x in mt["step_shapes"])
              and all(sum(x[t] for x in mt["step_shapes"])==mt["totals"][t]
                      for t in ("samples","history_tokens","candidates")),folder)
        runtime = {key:val for key,val in rt.items() if key not in ("torch_npu_file","libtorch_npu")}
        params = (runtime,ds,mt["step_shapes"])
        check(refs.setdefault(rank,params)==params,(name,rank,"changed model, shape or config"))
        check(abs(mt["last_loss"]-refs.setdefault(("loss",rank),mt["last_loss"]))<=.001,(name,rank,"last loss"))
    return log,dict(start=times[0],end=times[1],variant_sha256=sha(root/variant),overlay_sha256=sha(root/CKPT),
                    elf=ELF,**monitor)
