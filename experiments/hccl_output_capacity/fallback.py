"""Replay paired two-rank transfer timings. Standard library only, no NPU access."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DEST = HERE / "fallback"
SIZE = 3_009_491_280
GRID = range(16,512,16)
PINS = {
    "residue/evidence/scan/time0.csv":"12ca71d468a7e701aa89d05cd00767fc5f339e0a6de35bd67280e563d3353e31",
    "residue/evidence/scan/time1.csv":"be3c3337e8976d778c994b080caf4b34125b4d70f56e6ab3574f565a9ddc53e1",
    "residue/scan_blocks.csv":"dd2b4eda443b3654158a396f38823c3372256bd67d8e5303d003b7f88d14ea43",
    "residue/scan_controls.csv":"0d9a67d3bdbbd801afef601410427d4d3b534b102cd0df2b69229d27235a2c17",
    "residue/scan_summary.csv":"554e953c673651d197c215214c3937c43180a358d94370aa5a3c20f294a46d24",
    "slot/evidence/slot1/time0.csv":"952a343dc4200217234ea14eddd982b8ae54acadca75b7842967c54466661e42",
    "slot/evidence/slot1/time1.csv":"d99cafaa0e4b8e771a10b1a045b60b3e7aeeee4a17e98de82bc2b58196894ef9",
    "slot/blocks.csv":"f722c6419b5f35337a4e3aeb1c8e564d37552a7cf218cf77c29b6f1ccc003037",
}


def require(ok,*detail):
    if not ok:
        raise ValueError(*detail)


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def table(data):
    fp = io.StringIO()
    writer = csv.DictWriter(fp,fieldnames=list(data[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return fp.getvalue().encode("utf8")


def ms(value):
    return f"{value/1e6:.6f}"


def match(row,values):
    for k,v in values.items():
        require(str(v)==row[k],k,v,row)


def original(root):
    data = {}
    for path,pin in PINS.items():
        buf = (root/("Qwen3-MoE-Infra67-"+path)).read_bytes()
        require(sha256(buf).hexdigest()==pin,"original SHA-256",path)
        data[path] = rows(buf)
    return data


def project(data):
    # Keep both ranks and all measured samples, without operator logs or host metadata.
    def join(prefix,fields):
        a,b = (data[prefix+f"/time{r}.csv"] for r in (0,1))
        out = []
        for x,y in zip(a,b,strict=True):
            key = {k:x[k] for k in fields.split()}
            for r,v in enumerate((x,y)):
                match(v,dict(**key,rank=r,verified=1))
                if "arm" in key:
                    arm,size = key["arm"],int(key["bytes"])
                    merged = r==1 and arm in ("U","F1")
                    staged = arm in ("P","U","F"+str(r))
                    match(v,dict(merged=int(merged),staged=int(staged),recv512=112*int(staged),
                                 send512=(size+112)%512 if merged else 0,
                                 send_alias=int(merged or (r==0 and not staged)),
                                 pre_bytes=r*size,back_bytes=size*int(staged),
                                 warmup=int(int(v["step"])<0)))
            out.append(dict(**key,rank0_ns=x["ns"],rank1_ns=y["ns"]))
        return table(out)
    return {"scan.csv":join("residue/evidence/scan","mode order block off0 off1 step"),
            "slot.csv":join("slot/evidence/slot1","group bytes order arm step")}


def slower(row,**key):
    match(row,key)
    a,b = int(row["rank0_ns"]),int(row["rank1_ns"])
    require(min(a,b)>0,"nonpositive time",row)
    return max(a,b)


def compare(originals,filename,computed):
    if not originals:
        return
    for r,want in zip(originals[filename],computed,strict=True):
        for k,v in want.items():
            # Historical tables used float ms, keep integer ns until output.
            if k.endswith("_ms"):
                require(round(float(r[k])*1e6)==round(float(v)*1e6),filename,k,v,r)
            else:
                match(r,{k:v})


def scan(pairs,originals):
    offsets = [(0,0)]
    for x in GRID:
        offsets.extend(((x,0),(0,x),(x,x)))
        if x%128==0:
            offsets.append((0,0))
    offsets.append((0,0))
    require(len(pairs)==1176 and len(offsets)==98,"scan coverage")
    data = iter(pairs)
    vals,first = {},{}
    blocks,controls = [],[]
    for mode in ("net","raw"):
        for order in (0,1):
            ref,heads = [],[]
            for block,(x,y) in enumerate(offsets if order==0 else reversed(offsets)):
                tag = dict(mode=mode,order=order,block=block,off0=x,off1=y)
                times = [slower(next(data),**tag,step=j) for j in range(3)]
                med = median(times)
                blocks.append(dict(**tag,t0_ms=ms(times[0]),t1_ms=ms(times[1]),t2_ms=ms(times[2]),med_ms=ms(med)))
                if x or y:
                    vals[mode,order,x,y] = med
                    first[mode,order,x,y] = times[0]
                else:
                    ref.append(med)
                    heads.append(times[0])
            vals[mode,order,0,0] = median(ref)
            first[mode,order,0,0] = median(heads)
            span = max(ref)-min(ref)
            require(len(ref)==5 and span<=3_000_000,"noisy controls",mode,order)
            controls.append(dict(mode=mode,order=order,n=5,median_ms=ms(median(ref)),
                min_ms=ms(min(ref)),max_ms=ms(max(ref)),span_ms=ms(span)))
    compare(originals,"residue/scan_blocks.csv",blocks)
    compare(originals,"residue/scan_controls.csv",controls)
    old,gains = [],{}
    for x,y in offsets:
        if x==y==0:
            continue
        row = dict(off0=x,off1=y)
        for mode in ("net","raw"):
            for order in (0,1):
                gain = vals[mode,order,0,0]-vals[mode,order,x,y]
                gains[mode,x,y,order] = gain
                row[f"{mode}{order}_ms"] = ms(vals[mode,order,x,y])
                row[f"{mode}{order}_saving_ms"] = ms(gain)
        row["keep"] = min(gains["net",x,y,o] for o in (0,1))>=8_000_000
        old.append(row)
    compare(originals,"residue/scan_summary.csv",old)
    result = []
    for x in GRID:
        row = dict(offset_B=x)
        for mode in ("net","raw"):
            for name,u,v in (("both",x,x),("only6",x,0),("only7",0,x)):
                for o in (0,1):
                    row[f"{mode}_{name}_{o}_ms"] = ms(gains[mode,u,v,o])
            row[mode+"_benefit"] = min(gains[mode,x,x,o] for o in (0,1))>=8_000_000
            row[mode+"_safe7"] = min(gains[mode,0,x,o] for o in (0,1))>=-3_000_000
            row[mode+"_joint"] = (row[mode+"_benefit"] and row[mode+"_safe7"]
                                   and min(gains[mode,x,0,o] for o in (0,1))>=-3_000_000)
        for o in (0,1):
            row[f"raw_only7_first_{o}_ms"] = ms(first["raw",o,0,0]-first["raw",o,0,x])
        result.append(row)
    return {"offsets.csv":table(result),"controls.csv":table(controls)}


def slot(pairs,originals):
    require(len(pairs)==156,"slot coverage")
    data = iter(pairs)
    out = []
    for group,size in (("pair",SIZE),("pair",2**30+336),("pair",2**31+80),("fallback",SIZE)):
        primary = group=="pair" and size==SIZE
        arms = ("R","P","U") if group=="pair" else ("R","F0","F1")
        for order in range(4 if primary else 2):
            dist = {}
            for arm in (arms if order%2==0 else reversed(arms)):
                tag = dict(group=group,bytes=size,order=order,arm=arm)
                steps = range(-2,5) if primary else range(-1,3)
                times = [slower(next(data),**tag,step=i) for i in steps]
                dist[arm] = times[2 if primary else 1:]
            for arm,times in dist.items():
                out.append(dict(group=group,bytes=size,order=order,arm=arm,
                    median_ms=ms(median(times)),first_ms=ms(times[0]),max_ms=ms(max(times)),
                    R_minus_arm_ms=ms(median(dist["R"])-median(times))))
    compare(originals,"slot/blocks.csv",out)
    return {"slot_results.csv":table(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals",type=Path,help="directory containing both original projects")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--build",action="store_true",help="create only new files using --originals")
    modes.add_argument("--check",action="store_true",help="compare with the archived files (default)")
    args = parser.parse_args()
    if args.build and not args.originals:
        parser.error("--build requires --originals")
    source = original(args.originals) if args.originals else None
    payload = project(source) if source else {k:(DEST/k).read_bytes().replace(b"\r\n",b"\n")
                                              for k in ("scan.csv","slot.csv")}
    payload.update(scan(rows(payload["scan.csv"]),source))
    payload.update(slot(rows(payload["slot.csv"]),source))
    payload["results.sha256"] = "".join(f"{sha256(buf).hexdigest()}  {name}\n"
                                       for name,buf in sorted(payload.items())).encode()
    if args.build:
        DEST.mkdir(exist_ok=True)
        require(not any((DEST/name).exists() for name in payload),"refuse overwrite")
    for name,buf in payload.items():
        target = DEST/name
        if args.build:
            with target.open("xb") as fp:
                fp.write(buf)
        else:
            require(target.read_bytes().replace(b"\r\n",b"\n")==buf,"output mismatch",name)
    print("verified",len(payload),"replay files",f"and {len(PINS)} original inputs" if source else "from paired timings")
    for key in ("net_benefit","net_joint","raw_benefit","raw_safe7","raw_joint"):
        print(key,[int(x["offset_B"]) for x in rows(payload["offsets.csv"]) if x[key]=="True"])


if __name__=="__main__":
    main()
