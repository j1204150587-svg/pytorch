"""Check interval arithmetic and report the evidence without loading large traces."""
import csv
from hashlib import sha256
import random
import statistics as st
import sys

sys.dont_write_bytecode = True
from bound import Clock, limits, HERE, ROOT, SCALE, PRIMARY, RATES


def arithmetic():
    rng = random.Random(1234)
    # Test inverse host mapping for monotone affine clocks. The implementation
    # also admits non-affine drift if its Lipschitz constant is bounded.
    for i in range(20000):
        rate = rng.choice(RATES)
        slope = rng.randint(-rate,rate)
        base = rng.randint(-250000,250000)
        a = rng.randint(-1000000000,1000000000)
        b = a+rng.randint(1,10000000)
        x = a+rng.randint(-1000000,b-a+1000000)
        y = x+rng.randint(1,10000000)
        anchors = sorted([a+rng.randint(-500000000,500000000) for _ in range(8)])
        low = [(t,base+t*slope//SCALE-rng.randrange(3000)) for t in anchors[::2]]
        up = [(t,base+t*slope//SCALE+1+rng.randrange(3000)) for t in anchors[1::2]]
        c = Clock(low,up,rate)
        assert c.slack >= 0
        assert c.upper(a) == min(v*SCALE+abs(t-a)*rate for t,v in up)
        lo,hi = c.window(a,b)
        assert all(lo*SCALE <= base*SCALE+t*slope <= hi*SCALE for t in (a,b))
        r,s = limits(a,b,x,y,lo,hi,rate)
        k = SCALE-slope
        actual = max(0,min(b*k,(y+base)*SCALE)-max(a*k,(x+base)*SCALE))
        assert r*k <= actual <= s*k,(a,b,x,y,lo,hi,r,s,actual,k)
    assert Clock([(1,100)],[(1,90)],50).slack < 0


def read(key):
    with (HERE / (key+".csv")).open("r",newline="",encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def group(rows,name,scale=1):
    values = [float(x[name])/scale for x in rows if x[name]]
    return tuple(round(x,6) for x in (min(values),st.mean(values),max(values)))


def main():
    arithmetic()
    for line in (HERE/"results.sha256").read_text().splitlines():
        digest,name=line.split("  ")
        assert sha256((HERE/name).read_bytes()).hexdigest() == digest
    assert sha256((ROOT.with_name("Qwen3-MoE-Infra67-mixed") /
        "event_native/NPUEvent.cpp").read_bytes()).hexdigest() == (
        "64c562524cc9d4ea9697a5d599ef50049053d53a6a40a77820e26f970ca5bda7")
    steps,queries,tails,sync,clocks,ws = (read(n) for n in
        ("steps","queries","tails","sync","clocks","workspace"))
    primary = [x for x in clocks if int(x["ppm"]) == PRIMARY]
    assert len(primary)==12
    print("launches",sum(int(x["launch_anchors"]) for x in primary),
          "negative",sum(int(x["negative_launches"]) for x in primary))
    print("D2H",sum(bool(x["hw_minus_d2h_ns"]) for x in sync),
          "negative latency",sum(int(x["hw_minus_d2h_ns"] or 0)>0 for x in sync))
    print("max Free mismatch ns",max(abs(int(x["free_diff_ns"])) for x in steps))
    print("tails",len(tails),"workspace",len(ws))
    assert len(queries)==36 and all(int(x["gt_endpoints"])==1 for x in queries)
    print("gt queries",group(queries,"count_gt"))
    for study,arm in (("private","b"),("private","p"),("scratch","b")):
        def select(rows):
            return [x for x in rows if x["study"]==study and x["run"].endswith(arm)
                    and int(x["step"])>=5 and int(x.get("ppm",PRIMARY))==PRIMARY]
        print(study,arm,"min/mean/max")
        q,s=select(queries),select(steps)
        assert len(q)==len(s)==8
        for k in ("count","total_ms","p50_us","p95_us","p99_us","max_us","gt_span_ns","count_gt"):
            print(k,group(q,k))
        for k in s[0]:
            if k.endswith("_ns"):
                print(k[:-3]+"_ms",group(s,k,1e6))
        gt=[x for x in select(tails) if x["enqueue"]=="Enqueue@aclnnGtScalar" and int(x["sweep_hi_ns"])]
        print("GT gaps with possible sweep overlap",len(gt))
        for k in ("duration","raw_post","post_lo","post_hi","prod_lo","prod_hi","query_lo","query_hi"):
            print(k+"_us",group(gt,k+"_ns",1e3))
    for r in RATES:
        s=[x for x in steps if x["step"]!="4" and x["run"].endswith("b") and int(x["ppm"])==r]
        assert len(s)==16
        print(r,"ppm pooled B min/mean/max")
        for k in ("raw_pre","pre_lo","pre_hi","prod_lo","prod_hi","queue_lo","queue_hi",
                  "empty_gt_hi","query_lo","query_hi","sweep_lo","sweep_hi"):
            print(k+"_ms",group(s,k+"_ns",1e6))


if __name__=="__main__":
    main()
