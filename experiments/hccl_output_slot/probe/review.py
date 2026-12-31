"""Read-only verification of both guarded ranks. Print JSON, including rejected trials."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys

from protocol import CASE, ELF, SIZES, blocks, check_info, geometry, require


def verify_runner(path):
    def read(suffix):
        return path.with_suffix(suffix).read_text(encoding="utf8",errors="replace")
    require(read(".exit").strip()=="0","incomplete run")
    log = read(".log")
    for line in ("POLICY default default 0 6,7","variant base 00000 mode inspect",
                 ELF+"  five/torch_npu/lib/libtorch_npu.so"):
        require(line in log,"missing runner evidence",line)
    before = read(".before")
    require(before.count("No process in device")==2 and "DEVICE_BUSY" not in before,"busy")
    monitor = read(".devices")
    parents = {pid for pid,ppid,cmd in re.findall(r"^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\S+)",monitor,re.M)
               if cmd in ("pt_elastic","torchrun")}
    workers = {pid for pid,ppid,cmd in re.findall(r"^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\S+)",monitor,re.M)
               if ppid in parents and cmd.startswith("python")}
    require("sampling failed" not in monitor,"device sampling failure")
    owners = [set(),set()]
    chip = None
    for line in monitor.splitlines():
        if line.startswith("chip 3/"):
            chip = int(line.split("/")[-1])
        pid = re.search(r"Process id:\s*(\d+)",line)
        if pid:
            require(chip in (0,1),"unknown chip")
            owners[chip].add(pid[1])
    for k in (0,1):
        require(re.search(rf"^\s*3\s+{k}\s+{6+k}\s+{6+k}\s+",before,re.M),"device map",k)
        require(len(owners[k])==1 and owners[k]<=workers,"worker mismatch",k,owners,workers)
    require(owners[0]!=owners[1],"two workers required")
    return [list(x)[0] for x in owners]


def summarize(ranks):
    cursor = 0
    pairs = []
    by_arm = defaultdict(list)
    for group,size,order,arm,warm,samples in blocks():
        values,peaks = [],[]
        for step in range(-warm,samples):
            times = []
            for rank,rows in enumerate(ranks):
                row = rows[cursor]
                plan = geometry(rank,size,arm)
                fields = dict(rank=rank,group=group,bytes=size,order=order,arm=arm,step=step,
                    warmup=int(step<0),**plan,version_delta=plan["staged"],verified=1)
                for k,expected in fields.items():
                    require(str(row[k])==str(expected),"unexpected field",rank,cursor,k,row[k],expected)
                require(int(row["ns"])>0 and int(row["allocated"])>0,"invalid trial",rank,cursor)
                peak = int(row["peak"])-int(row["allocated"])
                require(peak==int(row["peak_delta"]) and peak>=plan["scratch_bytes"],
                        "invalid peak",rank,cursor,peak)
                times.append(int(row["ns"]))
            if step>=0:
                values.append(max(times)/1e6)
                peaks.append(peak)  # second rank, where the input is staged
            cursor += 1
        by_arm[group,size,order].append((arm,median(values),median(peaks),values[0],max(values)))
    require(len(ranks)==2 and all(len(rows)==cursor for rows in ranks),"unexpected row count")
    main,other,mem,failover,controls = [],[],[],[],[]
    for (group,size,order),rows in by_arm.items():
        ref = {k:(v,p) for k,v,p,_,_ in rows}
        r = ref["R"][0]
        for arm,ms,peak,first,maximum in rows:
            pairs.append(dict(group=group,bytes=size,order=order,arm=arm,median_ms=ms,
                first_ms=first,max_ms=maximum,R_minus_arm_ms=r-ms,rank1_peak_delta=peak))
        if group=="pair":
            (main if size==CASE else other).append(r-ref["U"][0])
            mem.append((ref["P"][1]-ref["U"][1])/size)
            if size==CASE:
                controls.append(r)
        else:
            failover.extend(r-ref[k][0] for k in ("F0","F1"))
    require(len(main)==4 and len(other)==2*(len(SIZES)-1) and len(failover)==4,"incomplete")
    stable = max(controls)-min(controls)<=3
    passed = stable and min(main)>=8 and min(other)>0 and min(mem)>=.99
    # A local fallback can leave one side using a poor layout. Reject a
    # one-sided regression >3 ms, even when joint transport passed.
    fallback = min(failover)>=-3
    return dict(trials_per_rank=cursor,R_range_ms=max(controls)-min(controls),
        primary_savings_ms=main,other_savings_ms=other,rank1_memory_saving_fraction_of_shard=mem,
        fallback_savings_ms=failover,transport_pass=passed,asymmetric_pass=fallback,
        eligible_for_native_prototype=passed and fallback,training_validated=False,blocks=pairs)


def main():
    require(len(sys.argv)==2,"usage: python -B probe/review.py NAME")
    path = Path(sys.argv[1])
    workers = verify_runner(path)
    rows,inputs = [],{}
    for rank in (0,1):
        info,table = path/f"info{rank}.json",path/f"time{rank}.csv"
        check_info(json.loads(info.read_text(encoding="utf8")),rank)
        for item in (info,table):
            inputs[item.name] = sha256(item.read_bytes()).hexdigest()
        with table.open(encoding="utf8",newline="") as fp:
            rows.append(list(csv.DictReader(fp)))
    result = summarize(rows)
    print(json.dumps(dict(**result,inputs=inputs,workers=workers),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
