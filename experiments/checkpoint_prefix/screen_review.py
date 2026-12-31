"""Independently recompute BF interval differences and check evidence after l2/analyze.py."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
from statistics import mean

root=Path(__file__).resolve().parent
src=root/"l2"/"replay"
def require(ok,why):
    if not ok:raise ValueError(why)

def h(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def data(name):
    with (src/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def verify():
    require(h(root/'preview.tgz')=='c8149c1b8f862f664a2abb0b9e05d5a3667499b809b76b460920faeebc49c13e','trace archive')
    require(h(root/'refs/traces.sha256')=='34c3c70352ff091886340647c1529b3e3d74fab6b9c015d57f72f8549549680f','manifest')
    require(h(src/'summary.json')==h(root/'refs/prefix_check.json')==
            '37379253bd62a9a9ceb18dcbc8d6ae73cd81fb50207e807ec1be4332e79238cf','report')
    for item in (src/'results.sha256').read_text().splitlines():
        d,f=item.split('  ',1)
        require(h(src/f)==d,f)
    info=json.loads((src/'summary.json').read_bytes())
    require(info['structural_pass'] and info['pair']=='bf' and info['issue_count']==0,'structure')
    frames=data("frames")
    steps=data("steps")
    counter=data("counts")
    out=[]
    for seq,B,F in [('BF','db','df'),('FB','d2b','d2f')]:
        for device in ['6','7']:
            p,=[i for i in info['pairs'] if i['order']==seq and i['device']==int(device)]
            records=[]
            for step in ['4','5','6']:
                def val(items,arm):
                    return [x for x in items if x["run"]==arm and x["step"]==step and x["device"]==device]
                def diff(items,k):
                    x,=val(items,F)
                    y,=val(items,B)
                    return float(x[k])-float(y[k])
                def span(arm,k,start):
                    return sum(int(x[k])-int(x[start]) for x in val(frames,arm))/1e6
                for a in [B,F]:
                    rows=val(frames,a)
                    require(len(rows)==28 and {int(i["frame"]) for i in rows}==set(range(28)),a)
                    for row in rows:
                        side=row["primary_stream"]!=row["div_stream"]
                        require(side==(a==F) and row["inverse_stream"]==row["div_stream"],"lane")
                        if side:
                            require(int(row["zero_start_ns"])<int(row["sort_end_ns"])
                                and int(row["primary_end_ns"])>int(row["sort_start_ns"]),"sort coverage")
                for key,expected in [('auxiliary',112),('main',-112),('kernels',0),('replay',0)]:
                    require(diff(steps,key)==expected,key)
                for key,expected in [('event_record',168),('event_wait',56),('physical_without_profile',224),
                    ('physical_without_events_or_profile',0),('copies',0),('hostargs',0),('non_event',0)]:
                    require(diff(counter,key)==expected,key)
                early=span(B,"cumsum_end_ns","pre_end_ns")-span(F,"cumsum_end_ns","pre_end_ns")
                tail=span(B,"gather2_start_ns","gmm2_end_ns")-span(F,"gather2_start_ns","gmm2_end_ns")
                records.append(dict(order=seq,device=device,step=step,early_ms=round(early,9),
                   tail_ms=round(tail,9),union_ms=round(-diff(steps,'union_ms'),9),
                   extra_host_forward_ms=round(diff(steps,'host_forward_ms'),9)))
            for col,key in [('early_ms','saved_early_ms'),('tail_ms','saved_second_tail_ms'),('union_ms','saved_union_ms')]:
                require(abs(mean(i[col] for i in records)-p[key])<1e-6,key)
            require(p['saved_union_ms']>7.6 and p['saved_early_ms']>0,seq)
            out.extend(records)
    require(len(frames)==672 and len(steps)==len(counter)==24 and info["device_gate_pass"],"total")
    return out

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--check',action='store_true')
    rows=verify()
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    payload=buf.getvalue().encode()
    f=root/'screen_steps.csv'
    if args.parse_args().check:
        require(f.read_bytes()==payload,"changed table")
    else:
        with f.open("xb") as fp:fp.write(payload)
    print("PREFIX_SCREEN_OK", len(rows))
