"""Replay the frozen direct A/B archive. Only runs the unmodified CPU input generator."""
import argparse, csv, hashlib, importlib.util, io, json, sys, tarfile
from collections import defaultdict
from pathlib import Path
from statistics import median

PATH = Path(__file__).resolve().parent
OMITTED = {"inputs.sha256":"43cf68ac16bd69d3f61c04ae0061574395fbd70837e19106bbb80d6e4d8187d7",
           "padding.csv":"e8036a7f05df59a524ed37f399a6b17cb7e17a7d7484f10c8c866b912d0d9b1a"}


def check(x, msg):
    if not x:
        raise ValueError(msg)


def load_reference(root):
    global d
    for line in (PATH/"raw.sha256").read_text(encoding="utf-8").splitlines():
        pin, name = line.split("  ",1)
        if not name.endswith(".tgz"):
            check(hashlib.sha256((root/name).read_bytes()).hexdigest()==pin, name)
    base = root / "Qwen3-MoE-Infra67-registration/limits/direct/review.py"
    check(hashlib.sha256(base.read_bytes()).hexdigest() ==
          "d6415a22bed1d7d8807d16639692b2b0abbcbeae53078b735ffa8f6f15693b68", base)
    spec = importlib.util.spec_from_file_location("direct",base)
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    return base


def lengths(ev, runs):
    """Use only the pinned, unmodified generator to check padding. No timing here."""
    import torch
    check(torch.__version__ == "2.10.0+cpu", "PyTorch 2.10.0+cpu required")
    config = ev.obj("workload/configs/customer_proxy.json")
    torch.set_num_threads(2)
    import types
    mod = types.ModuleType("original_synthetic")
    sys.modules[mod.__name__] = mod
    exec(compile(ev.read("workload/synthetic_data.py"), "synthetic_data.py", "exec"), mod.__dict__)
    details = []
    for i in range(2):
        gen = torch.Generator(device="cpu").manual_seed(1234+i)
        shapes = []
        for step in range(1,61):
            x = mod.make_batch(config,1024,gen)
            n, seq = x["history_ids"].shape
            check((n,seq) == (1024,32), (i,step,n,seq))
            shape = dict(samples=n,history_tokens=int(x["history_valid"].sum()), candidates=x["targets"].shape[0])
            shapes.append(shape)
            details.append(dict(rank=i,step=step,padded=seq,**shape))
            del x
        for name in runs:
            met = ev.obj(f"{name}/rank00{i}/metrics.json")
            check(met["step_shapes"] == (shapes[3:6] if met["profiled"] else shapes[10:]), name)
    return details

# Each role has a fixed operation count in this workload. Matrix shape strings come
# from kernel_details.csv. Offsets are for this archive alone, never runtime guards.
X = 32768*1024
M = X*1024
G = 5*M
T = 1024*16*32*32*128
F = {
    -79:("Q",2*M,"32768,1024;2048,1024","32768,2048"),
    -70:("K",M,"32768,1024;1024,1024","32768,1024"),
    -61:("V",M,"32768,1024;1024,1024","32768,1024"),
    -41:("score",T,"1024,16,32,128;1024,16,32,128","1024,16,32,32"),
    -35:("probability",T,"1024,16,32,32;1024,16,32,128","1024,16,32,128"),
    -33:("O",2*M,"32768,2048;1024,2048","32768,1024"),
    -23:("router",X*32,"32768,1024;32,1024","32768,32"),
    0:("up",2*G,"163840,1024;32,2048,1024","163840,2048"),
    5:("down",G,"163840,1024;32,1024,1024","163840,1024"),
}
B = {
    0:("down",G,"163840,1024;32,1024,1024","163840,1024"),
    1:("down",G,"163840,1024;163840,1024","32,1024,1024"),
    12:("up",2*G,"163840,2048;32,2048,1024","163840,1024"),
    13:("up",2*G,"163840,2048;163840,1024","32,2048,1024"),
    36:("router",X*32,"32768,1024;32768,32","1024,32"),
    37:("router",X*32,"32768,32;32,1024","32768,1024"),
    58:("O",2*M,"32768,2048;32768,1024","2048,1024"),
    59:("O",2*M,"32768,1024;1024,2048","32768,2048"),
    62:("probability",T,"1024,16,32,32;1024,16,32,128","1024,16,32,128"),
    64:("probability",T,"1024,16,32,128;1024,16,32,128","1024,16,32,32"),
    69:("score",T,"1024,16,32,128;1024,16,32,32","1024,16,128,32"),
    70:("score",T,"1024,16,32,32;1024,16,32,128","1024,16,32,128"),
    97:("V",M,"32768,1024;32768,1024","1024,1024"),
    98:("V",M,"32768,1024;1024,1024","32768,1024"),
    119:("K",M,"32768,1024;32768,1024","1024,1024"),
    120:("K",M,"32768,1024;1024,1024","32768,1024"),
    142:("Q",2*M,"32768,1024;32768,2048","1024,2048"),
    143:("Q",2*M,"32768,2048;2048,1024","32768,1024"),
}
NORM = "Cast Pows ReduceMean Add Rsqrt Mul Cast Mul"
CUTS = {
    "input_norm":(range(-87,-79),NORM),
    "query_norm":(range(-78,-70),NORM),
    "query_cos":((-60,-59,-53),"Transpose Mul Add"),
    "softmax":(range(-40,-35),"Muls Add Cast SoftmaxV2 Cast"),
    "o_layout":((-34,),"Transpose"),
    "residual_norm":(range(-32,-23),"Add "+NORM),
    "router":((-22,-21,-6,-2,-1),"Cast SoftmaxV2 ScatterElementsV2 Cumsum Cast"),
    "gate":((1,2,4),"Slice Swish Mul"),
    "combine":((8,9,10,11),"GatherV3 Mul ReduceSum Add"),
}
CUT = {offset:(label,name) for label,(offsets,names) in CUTS.items()
       for offset,name in zip(offsets,names.split(),strict=True)}
N = 28
CHIP = 20*1.65e9


def tagged(ev):
    for run in ("da", "db"):
        b = int(run=="db")
        log = ev.read(run+".log").decode("utf8","replace")
        check(all(q in log for q in (f"variant addr{run[-1]} 00000 mode level2",
              f"CHECKPOINT_SIDE {b} AUDIT 0 PROGRESS 0", f"ADDR_CONF INPUT {b} AUDIT 0",
              ev.pins["overlay/checkpoint_progress.py"],d.ELF)),run)
        for i in range(2):
            path = f"{run}/rank00{i}/"
            rt, met = ev.obj(path+"runtime.json"), ev.obj(path+"metrics.json")
            check(rt["torch"] == "2.10.0+cpu" and list(rt["libtorch_npu"].values()) == [d.ELF]
                  and rt["seed"] == 1234 and rt["rank"] == i and rt["world_size"] == 2
                  and rt["top_k"] == 5 and rt["encoder_layers"] == N and rt["checkpoint_layers"]
                  and rt["batch_size_per_rank"] == 1024 and rt["deepspeed"] == "0.19.3"
                  and rt["num_experts"] == 32 and rt["expert_parallel_size"] == 1
                  and rt["warmup_steps"] == met["steps"] == 3 and met["skipped_steps"] == 0
                  and ev.obj(path+"deepspeed.json") == ev.obj("workload/configs/deepspeed_zero1_bf16.json"),path)
            info=ev.obj(ev.find(path, f"profiler_info_{i}.json"))["config"]["experimental_config"]
            check(info["_profiler_level"] == "Level2",path)


def parse(raw, trace, card, lvl):
    records = {}
    for row in d.contents(raw):
        if row["Name"].startswith("hcom_"):
            continue
        check(int(row["Device_id"]) == card,"card mismatch")
        key = d.ns(row["Start Time(us)"]),row["Name"]
        check(key not in records,"duplicate time and name")
        records[key] = row
    data = json.loads(trace)
    if isinstance(data,dict):
        data = data["traceEvents"]
    pid, = [e["pid"] for e in data if e.get("name") == "process_name"
            and e.get("args",{}).get("name") == "Ascend Hardware"]
    clocks=[e["args"]["MHz"] for e in data if e.get("ph")=="C" and e.get("name")=="AI Core Freq"]
    check(set(clocks) <= {1650} and (not lvl or clocks), "AI Core Freq")
    steps = defaultdict(lambda:defaultdict(list))
    for x in data:
        if x.get("pid") != pid or x.get("ph") != "X":
            continue
        args=x.get("args") or {}
        if not args.get("Task Type","").startswith(("KERNEL_", "AI_", "MIX_")):
            continue
        key = d.ns(x["ts"]), x["name"]
        r = records.pop(key)
        r["a"],r["dt"] = key[0], d.ns(x["dur"])
        r["sid"],r["task"] = int(x["tid"]),int(args["Task Id"])
        check(abs(r["dt"]-d.ns(r["Duration(us)"])) <= 1,"time mismatch")
        if lvl:
            check(r["task"] == int(r["Task ID"]) and r["sid"] == int(r["Stream ID"]), "L2 linkage")
        steps[int(r["Step Id"])+1][r["sid"]].append(r)
    check(not records and sorted(steps)==[4,5,6],"trace inventory")
    for groups in steps.values():
        for rows in groups.values():
            rows.sort(key=lambda r:r["a"])
    return steps,len(clocks)


def inspect(rows,tag,details,matrices,signatures):
    level = tag["level"]
    b = tag["arm"]=="b"
    gmm = {s:[i for i,r in enumerate(z) if r["Name"] == d.G] for s,z in rows.items()}
    hist = {s:len(g) for s,g in gmm.items() if g}
    check(hist == ({47:168,43:56} if b else {47:224}),hist)
    seen, fwd, rest, vec = set(),[],[],[]
    k0=0
    for phase in ("original","replay","backward"):
        side = phase=="replay" and b
        stream = 43 if side else 47
        z, anchors = rows[stream],gmm[stream]
        for j in range(N):
            ii = (2*j if phase=="original" or side else
                  56+6*j if phase=="replay" else 56+4*j if b else 58+6*j)
            base = anchors[ii]
            for offset,(role,mac,ins,outs) in (B if phase=="backward" else F).items():
                r=z[base+offset]
                kind = r["Name"].split("_")[-1]
                check(kind in ("MatMulV3","MatMulV2","GroupedMatmul","BatchMatMulV2")
                      and int(r["Block Num"]) == 20,(tag,phase,role,kind,offset))
                index = phase,offset
                check(signatures.setdefault(index,r["Name"]) == r["Name"],index)
                check((stream,base+offset) not in seen,"repeated matrix")
                seen.add((stream,base+offset))
                (fwd if phase=="original" else rest).append(r)
                if level:
                    actual = ";".join(r["Input Shapes"].strip('"').split(";")[:2])
                    check(actual==ins and r["Output Shapes"].strip('"')==outs and
                          r["Input Data Types"].split(";")[:2]==["DT_BF16","DT_BF16"] and
                          r["Output Data Types"]=="DT_BF16", (phase,index,actual,ins,outs))
                    if r["aic_total_cycles"] == "N/A":
                        check((tag["run"],tag["card"],tag["step"],r["task"])==("db",7,4,42093)
                              and r["aic_mac_time(us)"]==r["aic_mac_ratio"]=="N/A","unexpected PMU hole")
                        cycles=mac_us=via_ratio=None
                    else:
                        cycles=int(r["aic_total_cycles"])
                        # Output precision is 0.001. Allow 0.001 for the displayed ratio.
                        mac_us=float(r["aic_mac_time(us)"])
                        via_ratio=cycles*float(r["aic_mac_ratio"])/(20*1650)
                        check(abs(mac_us-via_ratio)<=.002+cycles*.001/(20*1650), (mac_us, via_ratio))
                    matrices.append(dict(**tag,phase=phase,layer=(j if phase=="original" else 27-j),
                        offset=offset,role=role,mac=mac,stream=stream,task=r["task"],start_ns=r["a"],
                        kernel=r["Name"],inputs=ins,output=outs,total_cycles=cycles,
                        ratio=r["aic_mac_ratio"],mac_us=mac_us,from_ratio_us=round(via_ratio,6) if via_ratio is not None else None))
                k0+=mac
            if phase=="original":
                for offset,(label,kind) in CUT.items():
                    r=z[base+offset]
                    key="cut",offset
                    check(signatures.setdefault(key,r["Name"])==r["Name"] and r["Name"].split("_")[-1]==kind,
                          (offset,kind,r["Name"]))
                    check((stream,base+offset) not in seen,"matrix counted as vector")
                    if level:
                        check(r["Type"]==kind,("vector",offset))
                    vec.append((j,offset,label,r))
    check(len(seen)==1008 and len(fwd)==252 and len(rest)==756 and len(vec)==N*len(CUT),"partition")
    main=rows[47]
    k, = [i for i,r in enumerate(main) if r["Name"]=="ApplyAdamW1"]
    adam,cast = main[k:k+2]
    check(cast["Name"]=="aclnnInplaceCopy_CastAiCore_Cast",cast["Name"])
    if level:
        check(adam["Output Shapes"].strip('"') == ";".join(["1504745640"]*3)
              and cast["Input Shapes"].strip('"') == cast["Output Shapes"].strip('"') == "1504745640"
              and cast["Input Data Types"]=="FLOAT" and cast["Output Data Types"]=="DT_BF16","update")
    ordered=sorted(fwd+[r for *_,r in vec],key=lambda r:r["a"])
    check(len(ordered)==N*(len(CUT)+len(F)), "forward plan")
    stop=lambda r:r["a"]+r["dt"]
    check(all(stop(r)<=s["a"] for r,s in zip(ordered,ordered[1:])), "overlap fwd")
    end=stop(ordered[-1])
    begin=min(r["a"] for r in rest)
    last=max(map(stop,rest))
    check(end <= begin < last <= adam["a"] < stop(adam) <= cast["a"],"phase crossing")
    if not level:
        for j,offset,label,r in vec+[(None,"Adam","update",adam),(None,"Cast","update",cast)]:
            details.append(dict(**tag,layer=j,offset=offset,segment=label,stream=r["sid"],task=r["task"],
                                start_ns=r["a"],duration_ns=r["dt"],kernel=r["Name"]))
    return dict(**tag,main_gmm=hist[47],replay_gmm=hist.get(43,0),all_matrix=len(seen),
                encoder_mac=k0, fwd_count=len(fwd),later_count=len(rest),fwd_begin_ns=ordered[0]["a"],
                fwd_end_ns=end,later_begin_ns=begin,later_end_ns=last,adam_ns=adam["a"],cast_end_ns=stop(cast))

def read_all(ev,profiles):
    steps,selected,matrices,signatures=[],[],[],{}
    desired = {(run,6+i,name) for run in [*profiles,"da","db"] for i in range(2)
               for name in ("kernel_details.csv","trace_view.json")}
    held={}
    with tarfile.open(ev.archive,"r|gz",bufsize=2**20) as archive:
        for item in archive:
            parts=item.name.split("/")
            if len(parts)<4 or parts[1] not in ("rank000","rank001"):
                continue
            key=run,card,name=parts[0],int(parts[1][-1])+6,parts[-1]
            if key not in desired:
                continue
            desired.remove(key)
            raw=archive.extractfile(item).read()
            check(d.digest(raw)==ev.traces[item.name],item.name)
            ev.inputs["traces.tgz/"+item.name]=d.digest(raw)
            if name=="kernel_details.csv":
                held[run,card]=raw
                continue
            level=2 if run[0]=="d" else 0
            groups,clock_samples=parse(held.pop((run,card)),raw,card,level)
            last=-1
            for step in d.STEPS:
                tag=dict(level=level,run=run,arm=run[-1],card=card,step=step)
                row=inspect(groups[step],tag,selected,matrices,signatures)
                check(row["fwd_begin_ns"]>=last,"next step overlap")
                last=row["cast_end_ns"]
                row["run_clock_samples"]=clock_samples
                steps.append(row)
            print("checked",run,card,flush=True)
            del raw,groups
    check(not desired and not held and len(steps)==36 and len(matrices)==12*1008,"not complete")
    return steps,selected,matrices

def aggregate(steady,selected,matrices):
    by_pos=defaultdict(list)
    for e in selected:
        by_pos[e["segment"],e["offset"]].append(e)
    minima=[]
    for (segment,off),group in by_pos.items():
        count=1 if segment=="update" else N
        check(len(group)==24*count,(segment,off))
        best=min(group,key=lambda x:x["duration_ns"])
        minima.append(dict(**best,observations=len(group),per_step=count,
                           minimum_ms=best["duration_ns"]*count/1e6))
    V=sum(r["duration_ns"]*N for r in minima if r["segment"]!="update")/1e6
    branches={"query_norm","query_cos","softmax"}
    strict=sum(r["duration_ns"]*N for r in minima if r["offset"] in (-6,-2,-1,1,2,4,8,9,10))/1e6
    shared=sum(r["duration_ns"]*N for r in minima if r["segment"] not in branches|{"update"})/1e6
    U=sum(r["duration_ns"] for r in minima if r["segment"]=="update")/1e6
    by_step,by_role=defaultdict(list),defaultdict(list)
    for e in matrices:
        by_step[e["run"],e["card"],e["step"]].append(e)
        by_role[e["phase"],e["offset"]].append(e)
    roles=[]
    for (phase,offset),group in by_role.items():
        rep=group[0]
        fields=("role","mac","kernel","inputs","output")
        check(len(group)==12*N and all(len({r[k] for r in group})==1 for k in fields), (phase,offset))
        valid=[r for r in group if r["mac_us"] is not None]
        mac_us=sum(r["mac_us"] for r in valid)
        roles.append(dict(phase=phase,offset=offset,**{k:rep[k] for k in fields},observations=len(group),
                          pmu_valid=len(valid),mean_mac_us=round(mac_us/len(valid),6),
                          effective_mac_per_mac_cycle=round(rep["mac"]*len(valid)/(mac_us*20*1650),4)))
    pmu=[]
    for (run,card,step),group in sorted(by_step.items()):
        for section in ("all","original","replay","backward"):
            subset=[r for r in group if section=="all" or r["phase"]==section]
            valid=[r for r in subset if r["mac_us"] is not None]
            missing=[r for r in subset if r["mac_us"] is None]
            good_mac=sum(r["mac"] for r in valid)
            mac_us=sum(r["mac_us"] for r in valid)
            via_ratio=sum(r["from_ratio_us"] for r in valid)
            pmu.append(dict(run=run,card=card,step=step,section=section,n=len(subset),valid=len(valid),
                            missed_tasks="|".join(str(r["task"]) for r in missing),
                            all_logical_mac=sum(r["mac"] for r in subset),valid_logical_mac=good_mac,
                            valid_mac_ms=round(mac_us/1e3,6),valid_via_ratio_ms=round(via_ratio/1e3,6),
                            effective_mac_per_mac_cycle=round(good_mac/(mac_us*20*1650),4)))
    macs={k:N*sum(r["mac"] for r in roles if r["phase"]==k) for k in ("original","replay","backward")}
    total=sum(macs.values())
    check(macs["original"]==macs["replay"]==macs["backward"]//2 and total==81415400062976,"MAC classes")
    kv=N*sum(r["mac"] for r in roles if r["phase"]=="original" and r["role"] in ("K","V"))
    baseline=median(r["ms"] for r in steady if r["arm"]=="a")
    target=baseline/10
    speed=median(next(r["ms"] for r in steady if r["pair"]==p and r["arm"]=="a")/
                 next(r["ms"] for r in steady if r["pair"]==p and r["arm"]=="b") for p in range(1,5))
    table=[]
    for rate in (4096,6144,7168,8192,8448,9216,12288):
        matrix_all=total*1000/(CHIP*rate)
        matrix_q=(total-kv)*1000/(CHIP*rate)
        for vector_speed in (1,2,2.5,3,3.5,4,4.5,5,6,10):
            q=matrix_q+V/vector_speed
            # All three inequalities cover the same phases. Use the largest one.
            # UPDATE follows all gradients and the replay.
            narrow=matrix_all+strict/vector_speed
            common=matrix_all+shared/vector_speed
            plain=max(q,common)
            plus=plain+U/vector_speed
            table.append(dict(mac_per_cycle=rate,vector_speed=vector_speed,
                every_matrix_ms=round(matrix_all,6),q_matrix_ms=round(matrix_q,6),
                expert_only_ms=round(narrow,6),expert_only_cap_x=round(baseline/narrow,6),
                shared_ms=round(common,6),shared_cap_x=round(baseline/common,6),q_ms=round(q,6),
                q_vectors_ms=round(V/vector_speed,6),post_update_ms=round(U/vector_speed,6),
                no_update_min_ms=round(plain,6),no_update_cap_x=round(baseline/plain,6),
                with_update_min_ms=round(plus,6),with_update_cap_x=round(baseline/plus,6)))
    gap=target-(total-kv)*1e3/(CHIP*8192)
    info=dict(elf=d.ELF,measured_baseline_median_ms=baseline,measured_direct_ratio_median=speed,
              target_ceiling_ms=target,per_chip_per_step_mac=macs,all_mac=total,all_tflops=total*2e-12,
              removed_original_KV_mac=kv,q_accounted_mac=total-kv,q_accounted_tflops=(total-kv)*2e-12,
              all_mac_per_cycle_required=total/(CHIP*target*1e-3),selected_forward_per_step=N*len(CUT),
              vector_minimum_sum_ms=V,update_minimum_sum_ms=U,
              expert_minimum_sum_ms=strict, shared_minimum_sum_ms=shared,
              required_expert_speed_when_8192=strict/(target-total*1e3/(CHIP*8192)),
              required_shared_speed_when_8192=shared/(target-total*1e3/(CHIP*8192)),
              required_speed_over_minima_when_8192_no_update=V/gap,
              required_speed_over_minima_when_8192_with_update=(V+U)/gap,
              required_mac_rate_if_vectors_4x_with_update=(total-kv)/((target-(V+U)/4)*CHIP*1e-3),
              complete_steps_mac_ms=[r["valid_mac_ms"] for r in pmu if r["section"]=="all" and r["n"]==r["valid"]],
              missing_pmu=[e for e in matrices if e["mac_us"] is None])
    return minima,roles,pmu,table,info


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="Parent of the original experiment folders")
    ROOT=ap.parse_args().root.resolve()
    REG=ROOT/"Qwen3-MoE-Infra67-registration"
    BASE=load_reference(ROOT)
    ev=d.Evidence(REG)
    ev.inputs["limits/direct/review.py"]=d.digest(BASE.read_bytes())
    for path,pin in (("Qwen3-MoE-Infra67-schedule/limits/device_spec.txt",
                      "3694489f7c3b4e43a30b3b3bb7de16823f7b1938b649a561b8abb7d52fa483f3"),
                     ("Qwen3-MoE-Infra67-schedule/limits/max_clock.txt",
                      "0bf033fc05bfd52d6954d80baeb0b1d8e823336fa9c5e49a492cd8808434dc9f"),
                     ("Qwen3-MoE-Infra67-vector/evidence/refs/optimizer.log",
                      "3943e6964f612a9e600f33fe5b4e710307a685b09810a7d5ce8f9ff13dc12ead")):
        check(d.digest((ROOT/path).read_bytes())==pin,path)
        ev.inputs["../"+path]=pin
    steady,profiles,_=d.campaign(ev)
    tagged(ev)
    lengths_seen=lengths(ev,[r["run"] for r in steady]+list(profiles)+["da","db"])
    steps,selected,matrices=read_all(ev,profiles)
    minima,roles,pmu,table,info=aggregate(steady,selected,matrices)

    def store(name,value):
        if name in OMITTED:
            check(d.digest(value.encode())==OMITTED[name],name)
        else:
            check((PATH/name).read_text(encoding="utf-8")==value,name)

    for filename,lines in (("steady",steady),("padding",lengths_seen),("steps",steps),("minima",minima),
                           ("roles",roles),("pmu",pmu),("sensitivity",table)):
        stream=io.StringIO()
        writer=csv.DictWriter(stream,fieldnames=list(lines[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
        store(filename+".csv",stream.getvalue())
    store("summary.json",json.dumps(info,indent=2)+"\n")
    store("inputs.sha256","".join(f"{v}  {k}\n" for k,v in sorted(ev.inputs.items())))
    print("verified",len(ev.inputs),"inputs",len(steps),"rank steps",len(selected),
          "Level0 positions and",len(matrices),"Level2 matrices")


if __name__=="__main__":
    main()
