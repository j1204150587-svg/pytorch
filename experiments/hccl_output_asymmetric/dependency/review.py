"""Offline conditional bounds for the dense update following the frozen direct chain.

Python 3.11+ standard library. The --root directory contains the registration
and vector experiment folders. Reads archives in memory, never imports their
scripts. --check compares all generated files without writing to disk.
"""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import tarfile

HERE = Path(__file__).resolve().parent
REG = "Qwen3-MoE-Infra67-registration"
VEC = "Qwen3-MoE-Infra67-vector"
LOCK = "3d9b40adf28328b1a3193e4baa620d1cd61eeac4b8a408813e8a477325d55c84"
RESULTS = "c932e035d4100e4d3438301bccb0779363c245cece567dbdc5a1bb520cd21cba"
OPTIMIZER = "3943e6964f612a9e600f33fe5b4e710307a685b09810a7d5ce8f9ff13dc12ead"
SELECTED = "8f80db323256d7bd8fc2ec01f2aaa9fd0433ce516905ed8474227347ed62e9ea"
BOUNDS = "b86609eba5d6afa308b088cf944df8d51736cab6814266064ec224678c42a7d0"
DIRECT = ("p1_direct_1_1_a", "p1_direct_1_2_b", "p2_direct_1_1_b", "p2_direct_1_2_a")
DETAIL = ("da", "db")
STEPS = (4, 5, 6)
N, H = 3009491280, 1504745640
MUL = "aclnnInplaceMuls_MulAiCore_Mul"
ADAM = "ApplyAdamW1"
CAST = "aclnnInplaceCopy_CastAiCore_Cast"
ROLES = ("ar", "mul", "adam", "cast", "ag")
# Producer queue name and the required ancestor scopes in the training process.
OWNERS = {
    "ar": ("HcclAllreduce", "ranking_backward", "c10d::allreduce_"),
    "mul": ("aclnnInplaceMuls", "ranking_backward", "aten::mul_"),
    "adam": ("ApplyAdamW", "optimizer_step", "Optimizer.step#FusedAdam.step", "npu::npu_apply_adam_w"),
    "cast": ("aclnnInplaceCopy", "optimizer_step", "aten::copy_"),
    "ag": ("HcclAllGather", "optimizer_step", "c10d::_allgather_base_"),
}
SCHEMA = {
    MUL: (f"{N};", "FLOAT;FLOAT", str(N), "FLOAT"),
    ADAM: (";".join([str(H)]*3+[""]*7+[str(H)]), ";".join(["FLOAT"]*11),
           ";".join([str(H)]*3), "FLOAT;FLOAT;FLOAT"),
    CAST: (str(H), "FLOAT", str(H), "DT_BF16"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def manifest(raw):
    lines = raw.decode().splitlines()
    items = {n:h for h,n in (line.split("  ",1) for line in lines)}
    require(len(items)==len(lines), "Duplicate manifest path")
    return items


def read_csv(raw):
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))


def csv_bytes(rows):
    f = io.StringIO(newline="")
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def original(root):
    reg = root/REG
    used = {}
    def external(name,pin):
        data = (root/name).read_bytes()
        require(sha(data)==pin, name)
        used[name] = pin
        return data
    pin = manifest(external(REG+"/archives.sha256",LOCK))
    for name in ("results.tgz","traces.tgz"):
        with (reg/name).open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==pin[name], name)
        used[REG+"/"+name] = pin[name]
    text = external(VEC+"/evidence/refs/optimizer.log",OPTIMIZER).decode()
    for marker in ("param_partition.grad = grad_partition.to(", "self.optimizer.step()",
                   "self.update_lp_params()", "bf16_partitions[partition_id].data.copy_(fp32_partition.data)",
                   "all_gather_dp_groups(groups_flat=self.bf16_groups_flat,"):
        require(marker in text, marker)
    bounds = json.loads(external(REG+"/limits/direct/bounds.json",BOUNDS))
    starts = defaultdict(list)
    for row in read_csv(external(REG+"/limits/direct/selected.csv",SELECTED)):
        starts[row["run"],int(row["device"]),int(row["step"])].append(row)
    require(len(starts)==24, "Legacy chain inventory")
    pins = manifest(external(REG+"/measured/results.sha256",RESULTS))
    def read(name):
        return external(REG+"/measured/"+name,pins[name])
    def obj(name):
        return json.loads(read(name))
    cfg = obj("workload/configs/deepspeed_zero1_bf16.json")
    train = read("workload/train.py").decode()
    require(train.index("model.backward(loss)") < train.index("model.step()") < train.index("lookup_optimizer.step()")
            and cfg["zero_optimization"]["stage"]==1 and not cfg["zero_optimization"]["overlap_comm"]
            and cfg["gradient_accumulation_steps"]==1 and cfg["bf16"]["enabled"]
            and cfg["data_types"]["grad_accum_dtype"]==cfg["communication_data_type"]=="fp32",
            "Training or DeepSpeed setup")
    direct = obj("paired_direct.json")
    timings = []
    for i in range(1,5):
        group = direct["blocks"][f"steady{i}"]
        require(group["status"]=="accepted" and "".join(group["order"])==("ab" if i%2 else "ba"),i)
        [base] = [n for n in group["names"] if n.endswith("_a")]
        times = []
        for rank in (0,1):
            path = f"{base}/rank00{rank}/"
            runtime,met = obj(path+"runtime.json"),obj(path+"metrics.json")
            require(not met["profiled"] and runtime["warmup_steps"]==10 and met["steps"]==50
                    and met["skipped_steps"]==0 and met["totals"]["samples"]==51200,base)
            times.append(met["synchronized_seconds"])
        timings.append(1000*max(times)/50)
    require(timings==bounds["a_ms"] and median(timings)==bounds["median_A_ms"],"Baseline timing")
    for run in DIRECT+DETAIL:
        mode = "profile" if run in DIRECT else "level2"
        b = int(run.endswith("b"))
        log = read(run+".log").decode("utf8","replace")
        require(all(s in log for s in (f"variant addr{run[-1]} 00000 mode {mode}",
                f"CHECKPOINT_SIDE {b} AUDIT 0 PROGRESS 0", f"ADDR_CONF INPUT {b} AUDIT 0",
                pins["overlay/checkpoint_progress.py"])),run)
        for rank in (0,1):
            prefix = f"{run}/rank00{rank}/"
            runtime,met = obj(prefix+"runtime.json"),obj(prefix+"metrics.json")
            require(runtime["rank"]==rank and runtime["world_size"]==2 and runtime["seed"]==1234
                    and runtime["dense_parameters"]==N and runtime["batch_size_per_rank"]==1024
                    and runtime["deepspeed"]=="0.19.3" and runtime["dense_optimizer"]=="BF16_Optimizer"
                    and runtime["dense_base_optimizer"]=="FusedAdam" and runtime["warmup_steps"]==3
                    and list(runtime["libtorch_npu"].values())==[bounds["elf_sha256"]]
                    and obj(prefix+"deepspeed.json")==cfg and met["profiled"] and met["steps"]==3
                    and met["global_steps"]==6 and not met["skipped_steps"], prefix)
            [info] = [n for n in pins if n.startswith(prefix+"profile/") and n.endswith(f"/profiler_info_{rank}.json")]
            require(obj(info)["config"]["experimental_config"]["_profiler_level"]==
                    ("Level0" if run in DIRECT else "Level2"),info)
    return used,manifest(read("traces.sha256")),starts,bounds


def ns(us):
    # Keep full precision until conversion. Truncate fractional nanoseconds.
    return int(Decimal(str(us).strip())*1000)


def a(x):
    return ns(x["ts"])


def duration(x):
    return ns(x["dur"])


def end(x):
    return a(x)+duration(x)


def cid(x):
    return x["args"]["connection_id"]


def timeline(events):
    labels = {x["pid"]:x["args"]["name"] for x in events if x.get("name")=="process_name"}
    scopes = {name for values in OWNERS.values() for name in values[1:]}
    scopes.update(f"ProfilerStep#{step-1}" for step in STEPS)
    queues = {"Dequeue@"+values[0] for values in OWNERS.values()}
    hw,comm,cpu,consumers = [],[],[],[]
    launches,targets,producers = defaultdict(list),defaultdict(set),{}
    for x in events:
        kind,phase = x.get("cat"),x.get("ph")
        if kind=="HostToDevice":
            conn = int(x["id"]) >> 32
            if phase=="s":
                launches[conn].append(x)
            elif phase=="f":
                targets[conn].add((x["pid"],x["tid"],a(x)))
        if phase!="X":
            continue
        if labels.get(x["pid"])=="Ascend Hardware":
            hw.append(x)
        elif labels.get(x["pid"])=="Communication":
            comm.append(x)
        elif kind=="enqueue":
            producers[x["args"]["correlation_id"]] = x
        elif kind=="dequeue" and x["name"] in queues:
            consumers.append(x)
        elif kind=="cpu_op" and x["name"] in scopes:
            cpu.append(x)

    def owner(x,role,step):
        key = cid(x)
        require((x["pid"],x["tid"],a(x)) in targets[key], ("Device flow",key))
        [point] = launches[key]
        name,*expected = OWNERS[role]
        [service] = [d for d in consumers if d["tid"]==point["tid"] and d["name"]=="Dequeue@"+name
                     and a(d)<=a(point)<=end(d)]
        corr = service["args"]["correlation_id"]
        issue = producers[corr]
        require(issue["name"]=="Enqueue@"+name, ("Queue pair",corr))
        ancestors = {c["name"] for c in cpu if c["tid"]==issue["tid"] and
                     a(c)<=a(issue) and end(c)>=end(issue)}
        require({*expected,f"ProfilerStep#{step-1}"}<=ancestors, (role,step,key,ancestors))
        return corr
    return sorted(hw,key=a),sorted(comm,key=a),owner


def validate_kernel(row,ev,step,device,detail):
    args = ev["args"]
    require(row["Name"]==ev["name"] and int(row["Device_id"])==device and
            int(row["Step Id"])+1==step and abs(ns(row["Duration(us)"])-duration(ev))<=1,
            ("Kernel CSV",step,device,ev["name"]))
    if detail:
        sig = tuple(row[n].strip('"') for n in ("Input Shapes","Input Data Types",
                                                  "Output Shapes","Output Data Types"))
        require(sig==SCHEMA[ev["name"]] and int(row["Task ID"])==args["Task Id"] and
                int(row["Stream ID"])==args["Physic Stream Id"],("Level2 signature",sig))
        return " | ".join(sig)
    return ""


def communication(op,tasks,comm,role,detail):
    expected = (234,116) if role=="ar" else (60,29)
    require(op["args"]["alg_type"]=="RING-RING-NHR" and len(tasks)==sum(expected), (role,"DMA count"))
    on_main = []
    for stream,n in zip((45,13),expected):
        rows = [t for t in tasks if t["args"]["Physic Stream Id"]==stream]
        require(len(rows)==n and all(end(x)<=a(y) for x,y in zip(rows,rows[1:])), (role,stream))
        if stream==45:
            on_main = rows
    # Omit the two boundary tasks. Their 4-byte size is independently visible
    # only in the Level2 captures. Do not assign bytes or link types to Level0.
    if detail:
        require(all(t["args"]["size(B)"]==4 for t in (on_main[0],on_main[-1])), "Boundary tasks")
        tagged = {(e["args"]["task id"],a(e)):e for e in comm if e["name"] in ("Memcpy","Reduce_Inline")
                  and e["args"]["stream id"]==45 and a(op)<=a(e)<end(op)}
        transfers = [tagged[t["args"]["Task Id"],a(t)] for t in on_main[1:-1]]
        layout = ([("Memcpy","ON_CHIP"),("Reduce_Inline","SIO"),("Memcpy","ON_CHIP"),("Memcpy","SIO")]*58
                  if role=="ar" else [("Memcpy","ON_CHIP"),("Memcpy","SIO")]*29)
        require([(e["name"],e["args"]["link type"]) for e in transfers]==layout, ("Layout",role))
        # The Communication record describes message lengths. Hardware size(B)
        # differs for some Reduce_Inline tasks and cannot establish wire traffic.
        payload = sum(e["args"]["size(Byte)"] for e in transfers if e["args"]["link type"]=="SIO")
        require(payload==(N*4 if role=="ar" else H*2), ("Nominal SIO size",role,payload))
    return on_main[1:-1]


def profile(run,dev,raw,details,starts,outputs,positions):
    detail = run in DETAIL
    trace = json.loads(raw,parse_float=Decimal)
    hw,comm,owner = timeline(trace["traceEvents"] if isinstance(trace,dict) else trace)
    kernels = [x for x in hw if x["tid"]==47 and x["args"]["Task Type"].startswith(("KERNEL_","AI_","MIX_"))]
    all_dma = defaultdict(list)
    for x in hw:
        if x["name"]=="MEMCPY_ASYNC":
            all_dma[cid(x)].append(x)
    kernel_rows = {(ns(r["Start Time(us)"]),r["Name"]):r for r in read_csv(details) if r["Name"] in SCHEMA}
    dense = [x for x in kernels if x["name"]==ADAM]
    ar = [x for x in comm if x["name"].startswith("hcom_allReduce") and x["args"]["count"]==N
          and x["args"]["data_type"]=="FP32"]
    ag = [x for x in comm if x["name"].startswith("hcom_allGather") and x["args"]["count"]==H
          and x["args"]["data_type"]=="BFP16"]
    for step,reduce,adam,gather in zip(STEPS,ar,dense,ag,strict=True):
        tag = dict(level=2 if detail else 0,run=run,device=dev,step=step)
        r,g = all_dma[cid(reduce)],all_dma[cid(gather)]
        first,last = a(r[0]),max(map(end,g))
        r_end,g_start = max(map(end,r)),a(g[0])
        mul = next(x for x in kernels if a(x)>=r_end)
        cast = kernels[kernels.index(adam)+1]
        require(mul["name"]==MUL and cast["name"]==CAST and
                r_end<=a(mul)<end(mul)<=a(adam)<end(adam)<=a(cast)<end(cast)<=g_start,("Stage order",tag))
        parts = {}
        seq = []
        for role,ev in zip(ROLES,(reduce,mul,adam,cast,gather)):
            corr = owner(ev,role,step)
            seq.append(corr)
            schema = ""
            if role in ("ar","ag"):
                kept = communication(ev,all_dma[cid(ev)],comm,role,detail)
            else:
                schema = validate_kernel(kernel_rows[a(ev),ev["name"]],ev,step,dev,detail)
                kept = [ev]
            parts[role] = sum(map(duration,kept))
            outputs["anchors"].append(dict(**tag,role=role,host=" / ".join(OWNERS[role][1:]),
                  queue_id=corr,connection_id=cid(ev),event=ev["name"],physical_stream=kept[0]["tid"],
                  first_task=kept[0]["args"]["Task Id"],last_task=kept[-1]["args"]["Task Id"],
                  first_ns=a(kept[0]),end_ns=end(kept[-1]),tasks=len(kept),charged_ns=parts[role],
                  shape_types_in_out=schema))
            if not detail:
                for index,item in enumerate(kept,1):
                    positions[role,index].append((duration(item),run,dev,step,item["args"]["Task Id"],a(item)))
        require(seq==sorted(set(seq)),("Host queue order",tag))
        if detail:
            continue
        chain = starts[run,dev,step]
        tail = chain[-1]
        check_at = int(tail["start_ns"])
        [anchor] = [x for x in kernels if a(x)==check_at and x["name"]==tail["kernel"]]
        require(tail["position"]=="dx_21" and tail["layer"]=="0" and
                abs(duration(anchor)-int(tail["duration_ns"]))<=1 and end(anchor)<=first, ("Tail",tag))
        following = ""
        if step<6:
            row = starts[run,dev,step+1][0]
            [head] = [x for x in kernels if a(x)==int(row["start_ns"]) and x["name"]==row["kernel"]]
            following = a(head)
            require(last<=following, ("Cross-step boundary",tag))
        outputs["steps"].append(dict(**tag,dx_end_ns=end(anchor),first_ar_task_ns=first,
               last_ar_task_end_ns=r_end,first_ag_task_ns=g_start,last_ag_task_end_ns=last,
               next_fwd_ns=following,**{k+"_ns":v for k,v in parts.items()},
               adam_cast_ns=parts["adam"]+parts["cast"],total_ns=sum(parts.values())))
    print("Checked",run,dev,flush=True)


def calculate(root):
    used,pins,starts,bounds = original(root)
    outputs = defaultdict(list)
    positions = defaultdict(list)
    wanted = {(run,6+i,kind) for run in DIRECT+DETAIL for i in (0,1)
              for kind in ("kernel_details.csv","trace_view.json")}
    held = {}
    with tarfile.open(root/REG/"traces.tgz","r|gz",bufsize=2**20) as tar:
        for item in tar:
            name = item.name
            run,rank,*_ = name.split("/")+[""]
            if run not in DIRECT+DETAIL or rank not in ("rank000","rank001"):
                continue
            dev,kind = 6+int(rank[-1]),name.split("/")[-1]
            if kind not in ("kernel_details.csv","trace_view.json"):
                continue
            wanted.remove((run,dev,kind))
            data = tar.extractfile(item).read()
            require(sha(data)==pins[name],name)
            used[REG+"/traces.tgz/"+name] = pins[name]
            if kind=="kernel_details.csv":
                held[run,dev] = data
            else:
                profile(run,dev,data,held.pop((run,dev)),starts,outputs,positions)
    require(not wanted and not held and len(outputs["steps"])==24 and len(positions)==293,"Inventory")
    totals = defaultdict(int)
    for (role,index),rows in positions.items():
        require(len(rows)==24,("Missing task sample",role,index))
        ns_min,run,dev,step,task,t = min(rows)
        outputs["minima"].append(dict(role=role,ordinal=index,samples=len(rows),min_ns=ns_min,
                source_run=run,device=dev,step=step,task=task,start_ns=t))
        totals[role]+=ns_min
    base = bounds["median_A_ms"]
    old = bounds["conditional"]["both"]["chain420_ms"]
    for case,active in (("adam_only",("adam",)),("adam_cast",("adam","cast")),
                        ("no_communication",("mul","adam","cast")),
                        ("no_mul",("ar","adam","cast","ag")),("fixed_schedule",ROLES)):
        extra = sum(totals[k] for k in active)/1e6
        sample = min(sum(row[k+"_ns"] for k in active) for row in outputs["steps"])/1e6
        floor = (old+extra)/2
        outputs["sensitivity"].append(dict(case=case,roles=" ".join(active),update_minima_ms=extra,
            shortest_observation_ms=sample,legacy_minima_ms=old,half_ms=round(floor,7),
            conditional_x=round(base/floor,7),baseline_ms=base))
    files = {name+".csv":csv_bytes(rows) for name,rows in outputs.items()}
    files["inputs.sha256"] = "".join(f"{v}  {n}\n" for n,v in sorted(used.items())).encode()
    files["results.sha256"] = "".join(f"{sha(v)}  {n}\n" for n,v in sorted(files.items())).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE.parents[1])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true",help="Create new tables beside this script")
    args = parser.parse_args()
    files = calculate(args.root)
    for name,data in files.items():
        if args.check:
            require((HERE/name).read_bytes()==data, f"Replay differs: {name}")
        else:
            with (HERE/name).open("xb") as stream:
                stream.write(data)
    print("UPDATE_CHAIN_OK", "verified" if args.check else "created",len(files),"files")


if __name__=="__main__":
    main()
