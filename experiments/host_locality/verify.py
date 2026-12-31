"""Recalculate the report from six supplied tables. Standard library only."""
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable assertions before verification")


def table(name):
    with (HERE/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["study"], r["run"], int(r["device"]), int(r["step"])


def stats(row,values):
    q=st.quantiles(values,n=100,method="inclusive")
    for k,v in zip(("min","mean","p50","p95","p99","max"),
                   (min(values),st.mean(values),st.median(values),q[94],q[98],max(values))):
        assert round(v,6)==float(row[k]), (k,v,row)


def check_hashes():
    lines=(HERE/"results.sha256").read_text(encoding="utf-8").splitlines()
    names=set()
    for line in lines:
        digest, name=line.split("  ",1)
        assert Path(name).name==name and name not in names
        names.add(name)
        assert sha256((HERE/name).read_bytes()).hexdigest()==digest,name
    assert names=={k+".csv" for k in ("steps","arrival","process","budget","calls","trace")}


def phase():
    seq=table("steps")
    steps={key(r):r for r in seq}
    proc=table("process")
    assert len(seq)==len(steps)==1000 and len(proc)==20
    for r in proc:
        arm,run,device=r["study"],r["run"],int(r["device"])
        rows=[steps[arm,run,device,k] for k in range(11,61)]
        for x in rows:
            assert int(x["finish_ns"])-int(x["start_ns"])==round(float(x["h2d_ms"])*1e6)
            assert int(x["lookup_ns"])>int(x["finish_ns"])
            assert int(x["dense_bytes"])%(4*2328)==0
        h=[float(v["h2d_ms"]) for v in rows]
        stats(r,h)
        assert int(r["over76"])==sum(v>7.6 for v in h)
        assert int(r["odd_slower"])==sum(a>b for a,b in zip(h[::2],h[1::2]))
        scaled=[ms*4608/(int(v["dense_bytes"])//(4*2328)) for v,ms in zip(rows,h)]
        for label,series in (("odd_even_ms",h),("odd_even_scaled_ms",scaled)):
            assert round(st.mean(series[::2])-st.mean(series[1::2]),6)==float(r[label])
        assert int(r["hardware_samples"])==36 and int(r["major_fault_delta"])==0
    pending=set(steps)
    groups=defaultdict(list)
    overlap=defaultdict(int)
    for v in table("arrival"):
        arm,run,i=v["study"],v["run"],int(v["step"])
        a,b=[steps[arm,run,d,i] for d in (6,7)]
        for d,r in ((6,a),(7,b)):
            pending.remove(key(r))
            assert float(v[f"h2d{d}_ms"])==float(r["h2d_ms"])
        starts,ends,lookups=([int(r[k+"_ns"]) for r in (a,b)] for k in ("start","finish","lookup"))
        assert min(starts)==0 and starts[1]-starts[0]==int(v["start_skew_ns"])
        assert lookups[1]-lookups[0]==int(v["lookup_skew_ns"])
        assert int(v["flip"])==int((starts[1]-starts[0])*(lookups[1]-lookups[0])<0)
        assert int(v["combined_dense_bytes"])==sum(int(r["dense_bytes"]) for r in (a,b))
        budget=max(lookups)-max(t-(end-begin) for t,end,begin in zip(lookups,ends,starts))
        assert budget/1e6==float(v["ideal_ms"])
        overlap[arm]+=max(starts)<min(ends)
        groups[arm,run].append(v)
    assert not pending and len(groups)==10
    summary=table("budget")
    assert len(summary)==10 and sum(float(x["mean"])<4.6 for x in summary)==9
    for r in summary:
        items=groups[r["study"],r["run"]]
        assert len(items)==50
        stats(r,[float(x["ideal_ms"]) for x in items])
        assert int(r["flips"])==sum(int(x["flip"]) for x in items)
    for label in ("private","crossover"):
        rows=[r for (arm,_),values in groups.items() if arm==label for r in values]
        t=[float(x["ideal_ms"]) for x in rows]
        batch=[int(x["combined_dense_bytes"])/(1<<20) for x in rows]
        above=sum(abs(float(x["odd_even_ms"]))>1 for x in proc if x["study"]==label)
        print(label,"steps",len(rows),"flips",sum(int(x["flip"]) for x in rows),
              "overlap",overlap[label],"absolute odd-even delta over 1 ms",above)
        print("  ideal ms mean/p50/p95",round(st.mean(t),6),round(st.median(t),6),
              round(st.quantiles(t,n=100,method="inclusive")[94],6))
        print("  dense MiB",round(min(batch),6),round(max(batch),6))


def level2():
    identity=lambda v:(v["run"],v["device"],v["step"])
    groups=defaultdict(list)
    for v in table("calls"):
        groups[identity(v)].append(v)
        assert int(v["runtime_ns"])<=int(v["memcpy_ns"])
        assert int(v["empty_tensor_ns"])<=int(v["empty_strided_ns"])
    summary=table("trace")
    assert len(groups)==len(summary)==12
    for x in summary:
        vs=groups.pop(identity(x))
        assert len(vs)==7 and int(vs[0]["start_ns"])==0
        assert all(int(u["end_ns"])<=int(v["start_ns"]) for u,v in zip(vs,vs[1:]))
        assert int(vs[-1]["end_ns"])==int(x["span_ns"])
        for k in ("sync_ns","memcpy_ns","empty_strided_ns"):
            assert sum(int(v[k]) for v in vs)==int(x[k])
        large=sum(int(v["memcpy_ns"]) for v in vs if v["field"] in ("dense_features","numeric_features"))
        assert large==int(x["dense_and_numeric_ns"])
        assert int(x["pins_in_scope"])==int(x["my_enqueues"])==0
        assert int(x["all_enqueues"])==int(x["other_destroy"])
        assert int(x["span_ns"])==sum(int(x[k+"_ns"]) for k in ("sync","memcpy","empty_strided","remainder"))
    assert sum(int(x["other_destroy"]) for x in summary)==2
    for k in ("span","sync","memcpy","empty_strided","remainder","dense_and_numeric"):
        print(k,"ms",round(st.mean(int(x[k+"_ns"]) for x in summary)/1e6,6))
    print("dense and numeric percent",round(
        100*sum(int(x["dense_and_numeric_ns"]) for x in summary)/sum(int(x["memcpy_ns"]) for x in summary),4))


if __name__=="__main__":
    check_hashes()
    phase()
    level2()
    print("six supplied tables verified")
