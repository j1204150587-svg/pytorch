"""Partition the observed device delta and summarize per-step host quantiles. Python 3.11+."""
import argparse
import csv
import io
import json
import hashlib
from pathlib import Path
from statistics import median,mean

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'l2/replay'
def req(b,*msg):
    if not b:raise ValueError(*msg)
def read(n):
    with (SRC/n).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def save(n,rows,check):
    t=io.StringIO()
    w=csv.DictWriter(t,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    p=ROOT/n
    if check:req(p.read_bytes()==t.getvalue().encode(),n)
    else:
        with p.open('xb') as f:f.write(t.getvalue().encode())
def main(check):
    for line in (SRC/'results.sha256').read_text().splitlines():
        h,f=line.split('  ',1)
        req(hashlib.sha256((SRC/f).read_bytes()).hexdigest()==h,f)
    v=json.loads((SRC/'summary.json').read_bytes())
    req(v["frames"]==672 and v["transitions"]==648 and v["structural_pass"],v)
    q=read('transitions.csv')
    p=read('pairs.csv')
    cuts='0_4 5_8 9_10 11_20 21_22 23_44 45_46 47_66 67_68 69_82 83_172'.split()
    parts=[]
    for r in p[:4]:
        def rows(k):
            a=[s for s in q if s['run']==r[k] and s['device']==r['device']]
            req(len(a)==81 and len(set((t['step'],t['frame']) for t in a))==81,k)
            return a
        u,v=rows('control'),rows('candidate')
        def diff(key):
            return (sum(float(s[key]) for s in v)-sum(float(s[key]) for s in u))/3
        slices={'main_'+k:round(diff('main'+k+'_ms'),6) for k in cuts}
        req(abs(sum(slices.values())-diff('main_ms'))<1e-5,'main partition')
        total=-float(r['saved_union_ms'])
        inside=diff('pair_union_ms')
        outside=-float(r['saved_outside_pairs_ms'])
        req(abs(total-inside-outside)<1e-5,'whole union')
        parts.append(dict(order=r['order'],device=r['device'],**slices,
            main_total=round(diff('main_ms'),6),inner_slack=round(inside-diff('main_ms'),6),
            outside=round(outside,6),total=round(total,6),
            coverage_delta=round(diff('scatter_cover_ms'),6),
            matrix_delta=round(diff('matrix_overlap_ms'),6)))
    save('regions.csv',parts,check)
    lat=read('latency.csv')
    clocks=[]
    for dev in ['6','7']:
        for arm in ['b','n']:
            for kind,metric in [('non_event','enqueue'),('non_event','signed_delay'),('non_event','service'),
                               ('AscendCL@aclrtLaunchKernelWithHostArgs','api'),
                               ('AscendCL@aclrtMemcpyAsync','api'),
                               ('AscendCL@aclrtStreamWaitEvent','api')]:
                a=[r for r in lat if r['device']==dev and r['run'].endswith(arm) and r['kind']==kind and r['metric']==metric]
                req(len(a)==6 and len(set((r['run'],r['step']) for r in a))==6,dev,arm,kind)
                bounds={k:round(median(float(r[k]) for r in a),4) for k in ['p50_us','p95_us','p99_us']}
                clocks.append(dict(device=dev,arm=arm.upper(),kind=kind,metric=metric,
                    total=sum(int(r['count']) for r in a),**bounds,
                    maximum_us=max(float(r['maximum_us']) for r in a)))
    save('host.csv',clocks,check)
    print('NODE_PARTITION_OK',len(parts),len(clocks))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    main(p.parse_args().check)
