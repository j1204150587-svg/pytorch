"""Historical Level2 stress checks only. No run of a dual-gate policy is present."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import io
from pathlib import Path
from statistics import mean
import tarfile
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
STEPS = (4,5,6)
MS = 1_000_000
SCHEDULE = "Qwen3-MoE-Infra67-schedule"
MIXED = "Qwen3-MoE-Infra67-mixed"
PROGRESS_SHA = "e99dbee83ac8f4f1a121925fb43980997f858194d133c6ad92862f6074d96a5c"
# Archive, archive digest, manifest, manifest digest, legacy directory names.
SOURCES = {
    "schedule": (SCHEDULE+"-traces.tgz",
        "8bd710b6c521ad746439d236df3f7e5e74215d4b6eabb394abef09a10d735549",
        SCHEDULE+"/evidence/trace.sha256",
        "7a0b30fa0080b9b097b6bea5b4771c5fe2e7ad14b8db19d25b083a8af7fda069",
        {"da":"A","dd":"D","dp":"P","dq":"Q"}),
    "mixed": (MIXED+"/traces.tgz",
        "fd716865c1149881f70e8c815f6f7009cde289b77ec0c21a1fe70c0caab54ed0",
        MIXED+"/evidence/traces.sha256",
        "cf4cdd2dfbb3d8ad16c94d4ee4e028e508f35bd55df44e7f936c84f955b4fbec",
        {"da":"A","dd":"D","dtail":"T","doffset":"O"}),
}
GATES = {"P":(75,83), "Q":(83,83), "T":(132,90), "O":(128,90)}


class Span(NamedTuple):
    a: int
    b: int
    name: str
    core: str


def ensure(ok,*why):
    if not ok:
        raise ValueError(*why)


def load_checked(path,expected):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20), b""):
            h.update(block)
    ensure(h.hexdigest()==expected,"SHA-256 mismatch",path,h.hexdigest())


def parse(raw,device):
    groups=defaultdict(lambda:defaultdict(list))
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        if row["Name"].startswith("hcom_"):
            continue
        ensure(int(row["Device_id"])==device,"device",device)
        a=round(Decimal(row["Start Time(us)"])*1000)
        b=a+round(Decimal(row["Duration(us)"])*1000)
        groups[int(row["Step Id"])+1][int(row["Stream ID"])].append(
            Span(a,b,row["Name"],row["Accelerator Core"]))
    ensure(set(groups)==set(STEPS),"step coverage")
    return {s:sorted((sorted(xs) for xs in d.values()),key=len,reverse=True)
            for s,d in groups.items()}


def sources(root,study,out):
    archive,ha,manifest,hm,runs=SOURCES[study]
    load_checked(root/archive,ha)
    load_checked(root/manifest,hm)
    files={}
    for line in (root/manifest).read_text(encoding="utf-8-sig").splitlines():
        h,p=line.split("  ",1)
        if p.split("/")[0] in runs and p.endswith("/kernel_details.csv"):
            files[p]=h
    ensure(len(files)==8,"manifest",study)
    out["sources"].append(dict(study=study,archive=archive,archive_sha256=ha,
                               manifest=manifest,manifest_sha256=hm))
    raw={}
    with tarfile.open(root/archive,"r|gz") as stream:
        for f in stream:
            if f.name not in files:
                continue
            body=stream.extractfile(f).read()
            h=files.pop(f.name)
            ensure(sha256(body).hexdigest()==h,"CSV digest",f.name)
            run,rank,*_=f.name.split("/")
            ensure(rank in ("rank000","rank001"),"rank",rank)
            dev=6+int(rank[-1])
            label=runs[run]
            out["inputs"].append(dict(study=study,arm=label,device=dev,path=f.name,sha256=h))
            for s,lanes in parse(body,dev).items():
                raw[label,dev,s]=lanes
            if not files:
                break
    ensure(not files and len(raw)==24,"inputs",study)
    return raw


def names(xs):
    return [x.name for x in xs]


def split_serial(xs,replay):
    # A contains forward and replay on the same stream. Use only the second
    # 28 matches and then check every kernel name against that study's own D.
    pattern=names(replay[:96])
    seq=names(xs)
    starts=[i for i,n in enumerate(seq) if n==pattern[0] and seq[i:i+96]==pattern]
    ensure(len(starts)==56,"serial occurrences",len(starts))
    idx={i+j for i in starts[-28:] for j in range(96)}
    return [x for i,x in enumerate(xs) if i not in idx],[x for i,x in enumerate(xs) if i in idx]


def total(xs):
    return sum(x.b-x.a for x in xs)/MS


def measured(raw,study,out):
    for (mode,dev,step),lanes in sorted(raw.items()):
        ref,side=raw["D",dev,step]
        if mode=="A":
            xs,=lanes
            m,r=split_serial(xs,side)
        else:
            m,r=lanes
        ensure(names(m)==names(ref) and names(r)==names(side)==names(r[:96])*28,
               "unmatched order",study,mode,dev,step)
        gmm=[i for i,x in enumerate(m) if x.name.endswith("_GroupedMatmul")]
        starts=[i-9 for i in gmm[56::4]]
        ensure(len(starts)==28 and all(y-x==173 for x,y in zip(starts,starts[1:]))
               and gmm[56:]==[s+k for s in starts for k in (9,10,21,22)],"anchors",mode)
        for j,offset in enumerate(starts[:-1],1):
            x,y=m[offset:offset+173],r[96*j:96*(j+1)]
            ensure(all(y[i].name.endswith("_GroupedMatmul") for i in (87,92)),
                   "replay matrix",mode)
            gate,prev,after="","",""
            if mode in GATES:
                nxt,gate=GATES[mode]
                gap,index=max((b.a-a.b,i) for i,(a,b) in enumerate(zip(y,y[1:]),1))
                prev=min(range(173),key=lambda t:abs(x[t].b-y[index].a))
                ensure(index==gate and gap>100000 and prev==nxt-1,"gate gap",mode,j,index,prev)
                after=next(i for i,v in enumerate(x) if v.b>=y[89].b)
            row=dict(study=study,arm=mode,device=dev,step=step,pair=j,
                gap_before_side=gate,nearest_main_end=prev,main_at_side89_end=after,
                serial_only=mode=="A",late_ms="" if mode=="A" else max(0,y[-1].b-x[-1].b)/MS,
                left_at_side89_end_ms="" if after=="" else (x[after].b-y[89].b)/MS)
            for a,b in ((21,74),(21,82),(49,66),(67,68),(75,78),(79,79),(83,105),
                        (106,107),(108,127),(128,172),(132,172)):
                row[f"main{a}_{b}_ms"]=total(x[a:b+1])
            row.update(side83_87_ms=total(y[83:88]),side87_ms=total(y[87:88]),
                       side83_95_ms=total(y[83:96]))
            out["historical"].append(row)
            if study=="mixed" and mode=="A":
                yield x,y


def progress(root,out):
    path=root/SCHEDULE/"analysis/progress.csv"
    load_checked(path,PROGRESS_SHA)
    counts=defaultdict(list)
    for r in csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()):
        ensure((r["run"],r["rank"])==("dd","rank000"),"progress source")
        counts[int(r["unpack"])].append(int(r["next_main"]))
    ensure(set(counts)==set(range(1,61)) and all(len(v)==81 and len(set(v))==1
           for v in counts.values()),"progress coverage")
    pct=defaultdict(list)
    for p in range(1,100):
        pct[counts[(p*60+99)//100][0]].append(p)
    for slot,ps in sorted(pct.items()):
        out["progress"].append(dict(next_main=slot,unpack_percent_min=min(ps),
            unpack_percent_max=max(ps),observed_pairs_rank000=81,source_sha256=PROGRESS_SHA))
    return sorted(slot for slot in pct if slot>=49)


def scan(xs,starts,out):
    # Hypothetical co-start of two units of work with unmodified *serial* A
    # durations. No queueing, dependence propagation or contention feedback.
    buckets=defaultdict(list)
    for main,replay in xs:
        times=[0]
        for k in main:
            times.append(times[-1]+k.b-k.a)
        mat=[(times[i],times[i+1]) for i,x in enumerate(main) if x.core in ("AI_CORE","MIX_AIC")]
        def covered(t,lo,idx):
            a=t+sum(x.b-x.a for x in replay[lo:idx])
            b=a+replay[idx].b-replay[idx].a
            return sum(max(0,min(b,v)-max(a,u)) for u,v in mat)/MS
        for a in starts:
            mid=times[a]+sum(x.b-x.a for x in replay[83:90])
            first=covered(times[a],83,87)
            for b in starts:
                if b<=a:
                    continue
                start=max(mid,times[b])
                second=covered(start,90,92)
                finish=start+sum(x.b-x.a for x in replay[90:])
                buckets[a,b].append((mid<times[b],(times[-1]-finish)/MS,first,second))
    for (a,b),rows in sorted(buckets.items()):
        ensure(len(rows)==162,"serial geometry")
        active,lead,first,second=zip(*rows)
        out["static_scenarios"].append(dict(first_main=a,second_main=b,n=162,
            both_gates_effective=sum(active),late=sum(t<0 for t in lead),
            min_lead_ms=min(lead),matrix87_overlap_ms=mean(first),matrix92_overlap_ms=mean(second),
            matrix_overlap_ms=mean(first)+mean(second),
            two_active_and_positive_lead=all(active) and min(lead)>0))


def summarize(out):
    groups=defaultdict(list)
    for r in out["historical"]:
        groups[r["study"],r["arm"],r["device"]].append(r)
    ensure(len(groups)==16 and all(len(g)==81 for g in groups.values()),"pair count")
    for dev in (6,7):
        def avg(study,arm,col):
            return mean(x[col+"_ms"] for x in groups[study,arm,dev])
        def cost(study,arm,col):
            return avg(study,arm,col)-avg(study,"D",col)
        for study in ("schedule","mixed"):
            rows=groups[study,"A",dev]
            gap=[x["side83_87_ms"]-x["main49_66_ms"] for x in rows]
            tail=[x["main132_172_ms"]-x["side83_95_ms"] for x in rows]
            out["windows"].append(dict(study=study,device=dev,n=len(rows),
                main49_66_ms=avg(study,"A","main49_66"),side83_87_ms=avg(study,"A","side83_87"),
                mean_deficit_ms=mean(gap),minimum_deficit_ms=min(gap),
                deficit_count=sum(v>0 for v in gap),main83_105_ms=avg(study,"A","main83_105"),
                mean_tail_slack_if_released_at132_ms=mean(tail),
                max_tail_slack_if_released_at132_ms=max(tail)))
        for first in ("P","Q"):
            # Count only the part already exposed by the first delay. P stops
            # at main 79. Q includes main 107, with its residual shown separately.
            benefit=-cost("schedule",first,"main21_74" if first=="P" else "main21_82")
            pressure=sum(cost("schedule",first,c) for c in
                         (("main75_78","main79_79") if first=="P" else ("main83_105","main106_107")))
            rows=groups["schedule",first,dev]
            ensure({r["main_at_side89_end"] for r in rows}==({80} if first=="P" else {107}),
                   "side #89 boundary",first)
            for second in ("O","T"):
                suffix=cost("mixed",second,"main128_172")
                late=cost("mixed",second,"late")
                out["stress_only"].append(dict(device=dev,first_reference=first,second_reference=second,
                    prefix_saved_vs_D_ms=benefit,first_penalty_vs_D_ms=pressure,
                    main_at_side89_end=rows[0]["main_at_side89_end"],
                    residual_at_side89_end_ms=mean(r["left_at_side89_end_ms"] for r in rows),
                    suffix_penalty_vs_D_ms=suffix,extra_late_ms=late,
                    hypothetical_balance_ms=benefit-pressure-suffix-late,screen_per_pair_ms=7.6/27))


def write(out,where,check):
    if not check:
        where.mkdir(parents=True,exist_ok=False)
    files={}
    for key,rows in sorted(out.items()):
        buf=io.StringIO()
        writer=csv.DictWriter(buf,rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:f"{v:.9f}" if isinstance(v,float) else v for k,v in row.items()})
        files[key+".csv"]=buf.getvalue().encode()
    files["tables.sha256"]="".join(f"{sha256(b).hexdigest()}  {p}\n" for p,b in files.items()).encode()
    if check:
        ensure({p.name for p in where.iterdir()}==set(files),"unexpected file list")
    for p,body in files.items():
        if check:
            ensure((where/p).read_bytes()==body,"output mismatch",p)
        else:
            (where/p).write_bytes(body)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs",type=Path,default=HERE.parents[1])
    p.add_argument("--out",type=Path,default=HERE/"tables")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    ensure(HERE in args.out.resolve().parents,"write only under firstnode/double")
    out=defaultdict(list)
    starts=progress(args.outputs,out)
    for study in SOURCES:
        raw=sources(args.outputs,study,out)
        examples=list(measured(raw,study,out))
        if study=="mixed":
            scan(examples,starts,out)
        print(study,"verified",flush=True)
        del raw
    summarize(out)
    active=[x for x in out["static_scenarios"] if x["two_active_and_positive_lead"]]
    print("Historical pairs",len(out["historical"]),"static scenarios",len(out["static_scenarios"]),
          "effective with positive lead",len(active),"min mean matrix overlap ms",
          min(x["matrix_overlap_ms"] for x in active))
    write(out,args.out,args.check)
    print("HISTORICAL_ONLY","verified" if args.check else "written",args.out)


if __name__=="__main__":
    main()
