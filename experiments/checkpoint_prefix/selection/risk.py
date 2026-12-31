"""Previous contention and a smaller conditional window, offline comparison only."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
from decimal import Decimal
import io

ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/"Qwen3-MoE-Infra67-scratch"/"l2"/"replay"
CURRENT=ROOT.parent/"Qwen3-MoE-Infra67-private"/"l2"/"replay"
if not __debug__:
    raise ValueError("Assertions required")


def read(path,pin):
    blob=path.read_bytes()
    assert sha256(blob).hexdigest()==pin, path
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8"))))


def summarize():
    prev=read(PREV/"frames.csv","6c8bc4fac5094b9d27f79b65d594cdf5369f18115bfa4999725f77fc0b9c5c48")
    ref=read(CURRENT/"frames.csv","ef88383a680470de1a3b786f4d422009f43b731552d9df5700d21ce16a869cb2")
    manifest=(ROOT/"results.sha256").read_text("utf-8")
    pin=next(row.split()[0] for row in manifest.splitlines() if row.endswith("  frames.csv"))
    window=read(ROOT/"frames.csv",pin)
    out=[]
    for p in ("d","d2"):
        for d in (6,7):
            def grouped(rows,name):
                bucket=[r for r in rows if r["run"]==p+name and int(r["device"])==d]
                assert len(bucket)==84
                return bucket
            base=grouped(prev,"b")
            sample=grouped(prev,"s")
            def per(rows,key):
                return sum(Decimal(r[key+"_us"]) for r in rows)/3000
            def val(t):
                return round(t,6)
            row=dict(old_pair="BS" if p=="d" else "SB",device=d)
            for tag in ("linear","primary","div","gather1","first_overlap","sort_to_cumsum_end"):
                before=per(base,tag)
                after=per(sample,tag)
                row[tag+"_b_ms"]=val(before)
                row[tag+"_s_ms"]=val(after)
                row[tag+"_extra_ms"]=val(after-before)
            out.append(row)
    compact=[]
    for p in ("d","d2"):
        for d in (6,7):
            for arm in ("b","p"):
                name=p+arm
                a=[r for r in ref if r["run"]==name and int(r["device"])==d]
                b=[r for r in window if r["run"]==name and int(r["device"])==d]
                assert len(a)==len(b)==84 and [r["frame"] for r in a]==[r["frame"] for r in b]
                marker=sum((int(r["sort_start_ns"])-int(r["sort_release_ns"])) for r in b)/3e6
                whole=sum((int(r["window_ns"])+int(r["sort_start_ns"])-int(r["sort_release_ns"])) for r in b)/3e6
                sort_only=sum(int(r["sort_ns"]) for r in b)/3e6
                div_only=sum(float(r["div_us"]) for r in a)/3000
                compact.append(dict(run=name,device=d,window_ms=round(whole,6),
                    release_to_sort_ms=round(marker,6),sort_and_post_ms=round(sort_only,6),
                    div_ms=round(div_only,6),sort_and_div_ms=round(sort_only+div_only,6),
                    retained_needed=round(7.6/(sort_only+div_only),6)))
    return out,compact


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    for rows,name in zip(summarize(),("history.csv","shorter.csv")):
        stream=io.StringIO(newline="")
        w=csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        data=stream.getvalue().encode()
        if args.check:
            assert (ROOT/name).read_bytes()==data
        else:
            with (ROOT/name).open("xb") as fp:
                fp.write(data)
        print(name,len(rows))
    print("PREFIX_RISK_OK")


if __name__=="__main__":
    main()
