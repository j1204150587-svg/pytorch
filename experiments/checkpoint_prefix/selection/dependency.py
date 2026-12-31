"""Inspect only the pre-existing mixed audit and original PRIVATE tables."""
from pathlib import Path
import argparse
import ast
from collections import defaultdict
import csv
from hashlib import sha256
import io
from statistics import median

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
MIXED=ROOT/"Qwen3-MoE-Infra67-mixed"
PRIVATE=ROOT/"Qwen3-MoE-Infra67-private"
if not __debug__:
    raise ValueError("Run with assertions enabled")


def verified(path, pin):
    data=path.read_bytes()
    assert sha256(data).hexdigest()==pin, path
    return data.decode("utf-8", errors="replace")


def inventory():
    text=verified(MIXED/"evidence/vs.log","ad0a93fb72738a96d5ecd35284fe10a041526c69702f7f3bac4446a104aa8443")
    verified(MIXED/"overlay/checkpoint_safe.py","9c71470f182d0bc22a96ac537407cacdb09cf9df472204e6b221a38f6aced168")
    old=verified(MIXED/"evidence/vl.log","06b8c9b8c720783a407e6b4849a15d8ef90ba7ac0914e86e931c6b0f07196577")
    old_scores={}
    for l in old.splitlines():
        if l.startswith("LEAF_AUDIT ") and " aten.new_zeros.default " in l:
            _,rank,frame,serial,watermark,func,opaque,write,move,desc=l.split(" ",9)
            assert serial=="126" and ast.literal_eval(desc)[0][2]=="-"
            old_scores[(rank,int(frame))]=ast.literal_eval(desc)[0][2]
    names=("aten._to_copy.default","aten._to_copy.default","aten.view.default","aten._to_copy.default",
           "aten.sort.default","aten.new_zeros.default","aten.ones_like.default","aten.scatter_add_.default",
           "aten.floor_divide.default","aten.index_select.default","aten.cumsum.default")
    ids=(92,97,123,124,125,126,127,128,129,129,130)
    reports=defaultdict(dict)
    for i,l in enumerate(text.splitlines(),1):
        if not l.startswith("LEAF_AUDIT ("):
            continue
        rank,frame,serial,watermark,func,opaque,write,move,desc=ast.literal_eval(l[11:])
        if (serial,func) not in zip(ids,names):
            continue
        entry=reports[rank,frame]
        assert (serial,func) not in entry
        entry[serial,func]=desc,i
    assert len(reports)==len(old_scores)==4
    result=[]
    for (rank,frame),table in sorted(reports.items()):
        rows=[table[k][0] for k in zip(ids,names)]
        lines=[table[k][1] for k in zip(ids,names)]
        assert lines==sorted(lines)
        converted,debug,view,integer_read,sort,scores,fill,write,divide,gather,cumsum=rows
        assert scores==debug and scores[0][1:]==("torch.bfloat16","93",False)
        assert view==integer_read==fill==[write[1]] and view[0][1:]==("torch.int64","-",False)
        assert write[0][0]==cumsum[0][0] and write[0][1:]==("torch.float32","127",False)
        assert write[2][1:]==("torch.float32","128",False)
        assert sort[0][1:]==("torch.float32","125",False)
        assert sort[0][0]!=scores[0][0] and sort[0][0]!=integer_read[0][0]
        result.append(dict(rank=rank,frame=frame,pre_score_line=lines[0],score_debug_read_line=lines[1],
            index_view_line=lines[2],index_read_line=lines[3],sort_line=lines[4],new_zeros_line=lines[5],
            ones_like_line=lines[6],write_line=lines[7],cumsum_line=lines[10],score_id=scores[0][0],
            score_token=scores[0][2],index_id=fill[0][0],index_token=fill[0][2],write_dst_id=write[0][0],
            write_source_id=write[2][0],sort_input_id=sort[0][0],earlier_vl_score_token=old_scores[rank,frame]))
    return result


def timing():
    links=verified(PRIVATE/"l2/replay/links.csv","27e6f3c6ba1f7366c2c668418fffd5ef7b318a49c82c0a57c8d476b689626902")
    buckets=defaultdict(dict)
    for row in csv.DictReader(io.StringIO(links)):
        key=row["run"],int(row["device"]),int(row["step"]),int(row["frame"])
        assert row["role"] not in buckets[key]
        buckets[key][row["role"]]=(int(row["start_ns"]),int(row["end_ns"]))
    assert len(buckets)==672
    details=[]
    for (run,device,step,frame),spans in sorted(buckets.items()):
        assert len(spans)==19
        r, f, inverse = spans["range"],spans["fill"],spans["inverse"]
        overlap=max(0,min(f[1],r[1])-max(f[0],r[0]))
        assert (overlap>0)==run.endswith("p")
        room=spans["gmm2"][1]-spans["gmm1"][0]-(inverse[1]-r[0])
        assert room>0
        details.append(dict(run=run,device=device,step=step,frame=frame,range_start_ns=r[0],
            range_end_ns=r[1],fill_start_ns=f[0],fill_end_ns=f[1],overlap_ns=overlap,
            fill_ns=f[1]-f[0],primary_ns=spans["primary"][1]-spans["primary"][0],
            room_ns=room))
    summary=[]
    for run,dev in sorted({(r["run"], r["device"]) for r in details}):
        x=[r for r in details if (r["run"], r["device"])==(run,dev)]
        assert len(x)==84
        summary.append(dict(run=run,device=dev,frames=len(x),overlap_count=sum(r["overlap_ns"]>0 for r in x),
            min_overlap_us=min(r["overlap_ns"] for r in x)/1000,p50_overlap_us=median(r["overlap_ns"] for r in x)/1000,
            fill_ms=round(sum(r["fill_ns"] for r in x)/3e6,6),
            primary_ms=round(sum(r["primary_ns"] for r in x)/3e6,6),
            room_min_ms=min(r["room_ns"] for r in x)/1e6))
    return details,summary


def dump(name,rows,check):
    buffer=io.StringIO(newline="")
    w=csv.DictWriter(buffer,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data=buffer.getvalue().encode()
    if check:
        assert (HERE/name).read_bytes()==data
    else:
        with (HERE/name).open("xb") as out:
            out.write(data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    records=inventory()
    details,summary=timing()
    for name, rows in zip(("leaf.csv","overlap.csv","overlap_summary.csv"),(records,details,summary)):
        dump(name,rows,args.check)
    print("PREFIX_DEPENDENCY_OK",len(records),len(details),len(summary))
