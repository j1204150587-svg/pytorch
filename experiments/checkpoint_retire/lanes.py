"""Locate side-stream idle intervals and the main-stream waits that consume them.
Offline Level2 only. Run with Python 3.11+, then repeat with --check.
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'l2'))
from ingest import STEPS, MAIN, RUNS, DEVICES, Trace, sources, require, one
from ingest import union

A = SimpleNamespace(archive=ROOT/'preview.tgz', manifest=ROOT/'refs/traces.sha256',
    archive_sha256='16015a90f04d530d49123ae0cfb187b7bac39b44559da4235d3e887f76679913',
    manifest_sha256='de0298047f72133efa06a6980889d069e8a919a52c96f4d36ed3991ea2bc0779')
REPLAY, FORWARD = 42, 43


def clipped(lo, hi, t):
    return max(0, min(t, hi)-lo)


def analyze(run, dev, raw, rows, frames):
    t = Trace(raw['trace_view.json'])
    ks = t.kernels(raw['kernel_details.csv'], dev)
    for step in STEPS:
        by_lane = defaultdict(list)
        for h in t.by_step[step]:
            by_lane[h.sid].append(h)
        for lane in (REPLAY, FORWARD, MAIN):
            work = by_lane[lane]
            require(work and all(x.b<=y.a+1 for x,y in zip(work,work[1:])), 'lane overlap',run,dev,step,lane)
            gaps = []
            for x,y in zip(work,work[1:]):
                q,p,a = t.link(y)
                # Restrict all comparisons to the time while the same stream
                # has no visible task. Record/wait nodes count as busy.
                gaps.append((max(0,y.a-x.b),clipped(x.b,y.a,q.a),
                             clipped(x.b,y.a,a.a),clipped(x.b,y.a,a.b),
                             t.free.cover(x.b,min(y.a,a.b)) if x.b<min(y.a,a.b) else 0))
            row=dict(run=run,device=dev,step=step,stream=lane,tasks=len(work),
                gaps_before_api_end=sum(v[3]>0 for v in gaps))
            for i,k in enumerate(('visible_gap','before_enqueue','before_api','before_api_end','before_api_end_free')):
                row[k+'_ms']=sum(v[i] for v in gaps)/1e6
            rows.append(row)
        # A frame is 96 original recomputation kernels followed by the done
        # record. The *next* queue item waits on the main stream. Other event
        # records may also be present between frames for storage lifetime.
        work=by_lane[REPLAY]
        kernels=[(idx,x) for idx,x in enumerate(work) if x in ks[step]]
        require(len(kernels)==96*28, 'unexpected recompute length')
        end=None
        for j in range(28):
            l,first=kernels[96*j]
            h,last=kernels[96*j+95]
            require(h-l==95 and 'InplaceCopy' in first.n and 'IndexSelect' in last.n, 'frame boundary')
            done=work[h+1]
            q,_,_=t.link(done)
            require(done.n=='EVENT_RECORD' and t.eq[q.key+1].n=='Enqueue@wait_event','replay join')
            consume=one(t.by_q[q.key+1],'main wait')
            require(consume.sid==MAIN and consume.n=='EVENT_WAIT' and consume.b+1>=done.b,
                    'main wait mismatch',done,consume)
            start,pop,api=t.link(first)
            prev=work[l-1]
            require(l>0 and prev.n==('EVENT_WAIT' if not j else 'EVENT_RECORD'),'preceding event')
            require(not j or prev.a>=end-1,'unexpected frame order')
            frames.append(dict(run=run,device=dev,step=step,frame=j,first_task=first.task,
                last_task=last.task,done_cid=q.key,wait_cid=q.key+1,first_ns=first.a,done_ns=done.b,
                wait_ns=consume.a,prior_event_end_ns=prev.b,enqueue_ns=start.a,consumer_ns=pop.a,api_end_ns=api.b,
                gap_us=(first.a-prev.b)/1e3,before_enqueue_us=clipped(prev.b,first.a,start.a)/1e3,
                before_api_end_us=clipped(prev.b,first.a,api.b)/1e3,
                until_wait_us=(consume.a-done.b)/1e3,wait_us=consume.dt/1e3,
                free_us=t.free.cover(prev.b,first.a)/1e3))
            end=done.b


def main(check):
    out=ROOT/'lanes'
    frames,rows,summary=[],[],[]
    for r,d,raw,_ in sources(A,defaultdict(list)):
        analyze(r,d,raw,rows,frames)
    require(len(frames)==672 and len(rows)==72,'coverage')
    for r in RUNS:
        for d in DEVICES:
            key=lambda z:z['run']==r and z['device']==d
            ff=[z for z in frames if key(z)]
            transitions=[z for z in ff if z['frame']]
            require(len(ff)==84 and len(transitions)==81,'missing frame')
            agg=dict(run=r,device=d,frames=len(ff),transitions=len(transitions),
                     late_frames=sum(z['until_wait_us']<0 for z in ff),
                     min_until_wait_us=min(z['until_wait_us'] for z in ff),
                     median_until_wait_us=median(z['until_wait_us'] for z in transitions),
                     max_wait_us=max(z['wait_us'] for z in ff))
            for k in ('gap','before_enqueue','before_api_end','free'):
                agg['transition_'+k+'_ms']=round(sum(z[k+'_us'] for z in transitions)/3000,6)
            for lane in (REPLAY,FORWARD,MAIN):
                ww=[z for z in rows if key(z) and z['stream']==lane]
                for k in ('before_api_end','before_api_end_free'):
                    agg[f'stream{lane}_{k}_ms']=round(sum(z[k+'_ms'] for z in ww)/3,6)
            summary.append(agg)
    if not check:
        out.mkdir()
    hashes=[]
    for name, data in [('steps',rows),('frames',frames),('summary',summary)]:
        buf=StringIO()
        w=csv.DictWriter(buf, fieldnames=data[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(data,key=lambda z:tuple(z.values())))
        body=buf.getvalue().encode()
        path=out/(name+'.csv')
        if check:
            require(body==path.read_bytes(),'CSV changed',name)
        else:
            path.write_bytes(body)
        hashes.append(sha256(body).hexdigest()+'  '+path.name)
    print('\n'.join(hashes))
    print('LANES_OK',len(summary),len(rows),len(frames),'checked' if check else 'created')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    main(p.parse_args().check)
