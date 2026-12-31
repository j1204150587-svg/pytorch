"""Second calculation from the two original metrics.json, phases.json and Level0 step CSVs.
Read-only. Never import the timing runner or its decision code. For finished groups only.
"""
import argparse
import csv
import json
from collections import defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean, median

def load(p):
    return json.loads(p.read_bytes())

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def check(ok,*info):
    if not ok:
        raise ValueError(*info)

def eq(x,y,*info):
    check(isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-9),*info,x,y)

PASS = "screen_passed_review_correctness_and_traces"


def check_sequence(plan, seq):
    check(list(plan["blocks"])==[k for k,_ in seq],"wrong accepted blocks")
    pending=iter(plan["attempts"])
    for block,order in seq:
        for i in (1,2,3):
            item=next(pending,None)
            check(item and item["trial"]==i and item["block"]==block and item["order"]==order,
                  "wrong trial",block,i)
            if item["status"]=="accepted":
                check(item==plan["blocks"][block],"accepted mismatch",block)
                break
            check(item["status"]=="excluded" and item.get("reason"),"incorrect exclusion",block)
        else:
            raise ValueError("no accepted trial",block)
    check(next(pending,None) is None,"unexpected attempts")


def run(root,g):
    manifest=load(root/f"paired_{g}.json")
    report,=read(root/f"paired_{g}_summary.csv")
    a,b={"bf":"bf","direct":"af","solo":"ao","dp":"ad"}[g]
    check(manifest["group"]==g and manifest["arms"]==a+b and manifest["retries"]==2
          and report["pair"]==a+"->"+b and report["all_off_reference"]==str(a=="a"),g)
    if g!="bf":
        prior="bf" if g=="direct" else "direct"
        check(run(root,prior)["verdict"]==PASS, "previous group not accepted",prior)
    if g in ("solo","dp"):
        trigger=load(root/"confirm"/(g+"_trigger.json"))
        check(trigger["group"]==g and trigger["arm"]=="sc"+b and
              trigger["direct_sha256"]==sha256((root/"paired_direct.json").read_bytes()).hexdigest() and
              trigger["direct_summary_sha256"]==sha256((root/"paired_direct_summary.csv").read_bytes()).hexdigest()
              and all(trigger[k].strip() for k in ("evidence","mechanism","falsifier")),"trigger",g)
    controls="ab" if g=="bf" else "a"
    phase_times={}
    times={}
    ratios=[]
    profile=defaultdict(list)
    diag=root/f"diag_{g}_level0.json"
    data=[manifest]+([load(diag)] if diag.exists() else [])
    def pairs(stage,count):
        return [(stage+str(i), a+b if i%2 else b+a) for i in range(1,count+1)]
    seq=[("steady_"+k*2,k*2) for k in controls]
    seq.extend(("phase_"+k*2+wave,k*2) for wave in ("","2") for k in controls)
    seq.extend(pairs("steady",4))
    if report["timing"]=="True":
        seq.extend(pairs("phase",4))
        if report["attribution"]=="True":
            seq.extend(pairs("profile",2))
    check_sequence(manifest,seq)
    if diag.exists():
        check(data[1]["binding"]["group"]==g and
              data[1]["binding"]["purpose"]=="diagnostic_only_after_input_confounded",g)
        check_sequence(data[1],pairs("profile",2))
    totals=defaultdict(list)
    seen=set()
    refs={}
    losses=defaultdict(list)
    for repo in data:
        for att in repo["attempts"]:
            if att["status"]!="accepted":
                check(att["status"]!="running","unfinished",att["block"])
                continue
            block=att["block"]
            sampling=repo is not manifest or block.startswith("profile")
            segment=not sampling and block.startswith("phase")
            count=3 if sampling else 50
            duration={}
            check(len(att["names"])==len(att["order"])==2,block)
            for name,arm in zip(att["names"],att["order"]):
                check(name not in seen,name)
                seen.add(name)
                secs=[]
                for r in (0,1):
                    d=r+6
                    p=root/name/f"rank{r:03d}"
                    m=load(p/"metrics.json")
                    rt=load(p/"runtime.json")
                    shape=m["step_shapes"]
                    n=rt["warmup_steps"]
                    check(rt["rank"]==r and rt["world_size"]==2 and rt["device"]==f"npu:{r}"
                          and rt["seed"]==1234 and rt["batch_size_per_rank"]==1024
                          and n==(3 if sampling else 10) and not rt["audit_updates"]
                          and not rt["audited_losses"] and rt["profiled"]==m["profiled"]==sampling
                          and m["global_steps"]==n+count and not m["skipped_steps"]
                          and m["steps"]==len(shape)==count and all(x["samples"]==1024 for x in shape),name,r)
                    check(shape==refs.setdefault((count,r),shape),name,r,"step order")
                    check({k:sum(t[k] for t in shape) for k in ("samples","history_tokens","candidates")}==m["totals"],name,r)
                    check(rt["checkpoint_sha256"]["model.safetensors"]=="f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
                        and rt["model_config_sha256"]=="de74744a756984aead517c26f3e73d244daa3a87b9d06a8a358404ab0b6e24c6"
                        and rt["dense_parameters"]==3009491280 and rt["encoder_active_parameters"]==617545728
                        and rt["expert_parallel_size"]==1 and rt["checkpoint_layers"]
                        and rt["lookup_shards_per_rank"]==128 and rt["lookup_parameters_on_rank"]==368640
                        and list(rt["libtorch_npu"].values())==["d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75"],name,r)
                    losses[str(count)+"_"+str(d)].append(m["last_loss"])
                    secs.append(m["synchronized_seconds"])
                    if sampling:
                        path,=p.rglob("step_trace_time.csv")
                        rows=read(path)
                        check([int(x["Step"])+1 for x in rows]==[4,5,6] and all(int(x["Device_id"])==d for x in rows),name,r)
                        for x in rows:
                            # CSV Stage uses a separately rounded clock. Check
                            # closure within 1 us, always divide by raw Stage.
                            accounted=sum(float(x[k]) for k in ("Computing","Communication(Not Overlapped)","Free"))
                            check(abs(accounted-float(x["Stage"]))<=1,name,r,"Stage closure")
                        profile[arm,d].extend(rows)
                    elif segment:
                        rows=load(p/"phases.json")["records"][n:]
                        check(len(rows)==50,name,r)
                        vals={k:mean(x[k] for x in rows) for k in ("batch","h2d","forward","backward","dense_step","table_step")}
                        phase_times[block,arm,d]=vals
                        if "_" in block:
                            totals[arm,d].append(vals["batch"])
                ms=max(secs)*1000/count
                duration[arm]=ms
                if block.startswith("steady_"):
                    totals[arm,"ms"].append(ms)
            if "_" not in block and not sampling:
                j=int(block[-1])
                expected=(a+b) if j%2 else (b+a)
                check(att["order"]==expected,att)
                if not segment:
                    check(j==len(ratios)+1,j)
                    times[j]=duration
                    ratios.append(duration[a]/duration[b])
    noise={k:(max(totals[k,"ms"])/min(totals[k,"ms"])-1)*100 for k in controls}
    gate=max(.2,*noise.values())
    gains=[100*(x-1) for x in ratios]
    check(len(gains)==4,"need four pairs")
    ok=(median(gains)>gate and sum(x>0 for x in gains)>=3 and min(median(gains[::2]),median(gains[1::2]))>0)
    for k,v in (("speed",median(ratios)),("threshold_pct",gate),("gain",median(gains)),("lo",min(gains)),("hi",max(gains))):
        eq(report[k],v,k)
    check(str(ok)==report["timing"] and int(report["positive"])==sum(x>0 for x in gains),
          "time decision",ok)
    for k,v in (("forward",median(gains[::2])),("reverse",median(gains[1::2])),
                ("speed_min",min(ratios)),("speed_max",max(ratios)),("aa_pct",noise["a"])):
        eq(report[k],v,k)
    if g=="bf":
        eq(report["bb_pct"],noise["b"],"bb_pct")
    else:
        check(report["bb_pct"]=="","unexpected B/B")
    if not ok:
        check(report["attribution"]=="","unexpected phase decision")
    for i,k in enumerate((a,b)):
        label="ab"[i]
        eq(report[label+"_ms"],mean(row[k] for row in times.values()))
        eq(report[label+"_sps"],mean(2048000/row[k] for row in times.values()))
    phases={}
    if ok:
        clean=True
        for d in (6,7):
            bounds={}
            for k in controls:
                vals=totals[k,d]
                check(len(vals)==4,vals)
                bounds[k]=max(vals)-min(vals)
            data={}
            for field in ("batch","h2d","forward","backward","dense_step","table_step"):
                delta=[phase_times["phase"+str(i),a,d][field]-phase_times["phase"+str(i),b,d][field] for i in range(1,5)]
                data[field]=dict(forward=mean(delta[::2]),reverse=mean(delta[1::2]),overall=mean(delta))
            allowed=max(data["batch"].values())<=min(bounds.values())
            phases[d]=dict(bounds_ms=bounds,accepted=allowed,saved_ms=data)
            clean=clean and allowed
        check(str(clean)==report["attribution"],"attribution",clean,phases)
    levels={}
    if profile:
        tag=f"diag_{g}_level0" if diag.exists() else f"paired_{g}"
        reports=read(root/(tag+"_levels.csv"))
        check(len(reports)==len(profile)==4,tag)
        for arm in (a,b):
            for d in (6,7):
                rows=profile[arm,d]
                check(len(rows)==6,(arm,d,len(rows)))
                values={k.lower()+"_ms":sum(float(r[k]) for r in rows)/6000 for k in ("Computing","Stage","Free")}
                values["free_pct"]=100*values["free_ms"]/values["stage_ms"]
                record,=[r for r in reports if r["arm"]==arm and int(r["device"])==d]
                for key,value in values.items():
                    eq(record[key],value,key)
                levels[arm+str(d)]=values
    limit=bool(levels) and all(levels[b+str(d)]["free_pct"]<=70 for d in (6,7))
    expected=("timing_unconfirmed" if not ok else "input_confounded" if not clean else
              "free_limit_failed" if not limit else "screen_passed_review_correctness_and_traces")
    check(report["verdict"]==expected and bool(levels)==ok and diag.exists()==(expected=="input_confounded"),report)
    formal=bool(levels) and not diag.exists()
    check(report["free_limit"]==(str(limit) if formal else ""),"free decision")
    check(report["numeric_target_only"]==(str(median(ratios)>=10 and limit) if formal and g=="direct" else ""),
          "direct target flag")
    summary=dict(group=g,verdict=expected,diagnostic_level0=diag.exists(),accepted_runs=len(seen),
                 shapes={str(i)+"_"+str(j+6):sha256(json.dumps(v,sort_keys=True).encode()).hexdigest() for (i,j),v in refs.items()},
                 loss_range={k:max(v)-min(v) for k,v in losses.items()},
                 controls=noise,gate_pct=gate,paired_ms=times,gains=gains,median_speed=median(ratios),attribution=phases,level0=levels)
    check(max(summary["loss_range"].values())<=.001,"loss drift")
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("bf","direct","solo","dp"))
    p.add_argument("--root",type=Path,default=Path("evidence"))
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=json.dumps(run(args.root,args.group),indent=2,allow_nan=False)
    if args.out:
        with args.out.open("xb") as f:
            f.write((data+"\n").encode())
    print(data)
