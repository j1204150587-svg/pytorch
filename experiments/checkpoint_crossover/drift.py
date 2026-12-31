"""Additional descriptive diagnostics of CPU time and private anonymous page residency.
python -I -B -X utf8 drift.py [--check]
No performance decisions are made here. Counts include the original warmups only in hit_checks.
"""
import argparse,csv,io,json,math,statistics as st
from collections import Counter, defaultdict
from pathlib import Path
NAMES='p1b p2b p1s p2s c1x c2x c3x c4x'.split()
def read(p):
    with open(p,encoding='utf8',newline='') as fp:return list(csv.DictReader(fp))
def data(p):return json.loads(p.read_bytes())
def average(rows,key):return st.fmean(float(r[key]) for r in rows)
def total(rows,key):return sum(int(r[key]) for r in rows)
def corr(x,y):
    if min(len(set(x)),len(set(y)))<2:return None
    return st.correlation(x,y)
def run(base):
    evidence=base/'evidence'
    out=defaultdict(list)
    spans=defaultdict(list)
    pmu=read(base/'analysis/pmu.csv')
    raw_stage=read(base/'analysis/steps.csv')
    stage={(v['run'],int(v['device']),int(v['step'])):v for v in raw_stage}
    for v in pmu:
        if int(v['measured']):spans[v['run'],int(v['device']),v['span']].append(v)
    pages=read(evidence/'refs/locality.csv')+read(evidence/'refs/locality2.csv')
    assert len({(r['run'],r['rank'],r['slot']) for r in pages})==len(pages)
    assert all(r['run'] in NAMES and r['rank'] in ('0','1') for r in pages)
    health=read(evidence/'health.csv')
    by_pid=defaultdict(set)
    for row in health:
        if row['pid']:by_pid[row['run'],row['worker']].add(row['pid'])
    for dev in [6,7]:
        rank=dev-6
        for n in NAMES:
            cross=data(evidence/n/f'rank00{rank}'/'cross.json')
            steps=cross['steps']
            assert len(steps)==60
            for win,seq in [('all',steps),('measured',steps[10:])]:
                hits={k:total(seq,k) for k in ('active','activated','visits','calls','writes','joins','fallback','unexpected')}
                assert [hits[k] for k in ('activated','visits','calls','writes','joins','fallback','unexpected')]==[m*hits['active'] for m in (28,868,112,28,56,0,0)]
                out['hit_checks'].append(dict(run=n,device=dev,window=win,steps=len(seq),**hits))
            samples=[r for r in pages if r['run']==n and int(r['rank'])==rank]
            assert samples and all(by_pid[n,r['rank']]=={r['pid']} and int(r['slot']) in (110,170,230) for r in samples)
            region=Counter()
            for s in samples:
                start,end=int(s['begin_ns']),int(s['end_ns'])
                assert end-start==int(s['elapsed_ns'])>0
                for d in steps[10:]:
                    for name,a,b in [('batch','before','after'),('to_forward','after','forward'),('fb','forward','done')]:
                        if max(start,d[a][0])<min(end,d[b][0]):region[name]+=1
            out['pages'].append(dict(run=n,device=dev,samples=len(samples),
                avg_read_ms=average(samples,'elapsed_ns')/1e6,max_read_ms=max(int(s['elapsed_ns']) for s in samples)/1e6,
                min_pages=min(int(s['total_pages']) for s in samples),
                max_pages=max(int(s['total_pages']) for s in samples),
                local_percent=100*total(samples,'local_pages')/total(samples,'total_pages'),
                node0_percent=100*total(samples,'node0_pages')/total(samples,'total_pages'),
                intersect_batch=region['batch'],intersect_pre_forward=region['to_forward'],intersect_fb=region['fb']))
            for window in ('batch','forward','backward','fb'):
                z=spans[n,dev,window]
                assert len(z)==50
                host=[float(stage[n,dev,int(v['step'])][window+'_ms']) for v in z]
                ms=average(z,'elapsed_ms')
                t=average(z,'cpu_ms')
                c=average(z,'cycles')/1e6
                i=average(z,'inst')/1e6
                b=average(z,'back')/1e6
                out['process'].append(dict(device=dev,run=n,span=window,host_ms=st.fmean(host),
                    sd_ms=st.stdev(host),pmu_ms=ms,cpu_ms=t,wall_minus_cpu_ms=ms-t,cycles_m=c,
                    ins_m=i,ipc=i/c,front_m=average(z,'front')/1e6,back_m=b,cycles_minus_back_m=c-b,
                    cycles_per_cpu_ns=c/t,refill_i_k=average(z,'l1i')/1e3,refill_d_k=average(z,'l1d')/1e3,
                    l1i_mpki=average(z,'l1i')/1000/i,l1d_mpki=average(z,'l1d')/1000/i,
                    core_count=len(set(r['start_core'] for r in z)),end_changed=total(z,'core_changed'),
                    voluntary=total(z,'voluntary'),involuntary=total(z,'involuntary'),
                    min_pmu_ratio=min(float(v['running_fraction']) for v in z)))
        for span in ('batch','fb'):
            p=[v for v in out['process'] if v['device']==dev and v['span']==span]
            assert len(p)==8
            for subset,keys in [('all',NAMES),('cross',NAMES[4:]),('fixed_B',NAMES[:2]),('fixed_S',NAMES[2:4])]:
                q=[v for v in p if v['run'] in keys]
                high=max(q,key=lambda v:v['host_ms'])
                low=min(q,key=lambda v:v['host_ms'])
                ref=[v['host_ms'] for v in q]
                for k in ('host_ms','cpu_ms','wall_minus_cpu_ms','cycles_m','ins_m','ipc','front_m','back_m','cycles_minus_back_m','cycles_per_cpu_ns','refill_i_k','refill_d_k','end_changed','voluntary','involuntary'):
                    xs=[v[k] for v in q]
                    out['range'].append(dict(device=dev,span=span,subset=subset,metric=k,n=len(xs),
                        mean=st.fmean(xs),minimum=min(xs),maximum=max(xs),full_range=max(xs)-min(xs),
                        slow=high['run'],fast=low['run'],slow_minus_fast=high[k]-low[k],
                        pearson_to_ms=corr(xs,ref) if len(xs)>2 else None))
        # Compare the same CPU observed at the start of an input phase across launches.
        # Endpoint equality does not prove there were no intermediate migrations.
        values=defaultdict(list)
        for n in NAMES:
            for a in spans[n,dev,'batch']:
                values[n,int(a['start_core'])].append(a)
        cores=sorted({c for _,c in values})
        shared=[c for c in cores if all((n,c) in values for n in NAMES)]
        for n in NAMES:
            vals=[]
            for c in cores:
                v=values.get((n,c),[])
                if not v:continue
                avg=average(v,'elapsed_ms')
                if c in shared:vals.append(avg)
                out['cores'].append(dict(device=dev,run=n,core=c,n=len(v),in_all_runs=int(c in shared),
                   pmu_ms=avg,back_m=average(v,'back')/1e6,ins_m=average(v,'inst')/1e6,
                   cycles_m=average(v,'cycles')/1e6,changed=total(v,'core_changed')))
            out['core_means'].append(dict(device=dev,run=n,shared_cores=len(shared),
              observed=average(spans[n,dev,'batch'],'elapsed_ms'),equal_per_shared_core=st.fmean(vals) if vals else None))
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    folder=a.root/'drift'
    out=run(a.root)
    if a.check:
        assert set(p.stem for p in folder.glob('*.csv'))==set(out)
    else:
        folder.mkdir(exist_ok=False)
    for n,rows in out.items():
        fp=io.StringIO(newline='')
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        raw=fp.getvalue().encode()
        path=folder/(n+'.csv')
        if a.check:assert path.read_bytes()==raw,path
        else:path.write_bytes(raw)
    print('DRIFT_OK',[(k,len(v)) for k,v in out.items()])
if __name__=='__main__':
    assert __debug__
    main()
