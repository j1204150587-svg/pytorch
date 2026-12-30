"""Read event_probe/report.py and event_report.py CSVs. Do not use profiling time as e2e."""
from pathlib import Path
from statistics import median,mean
import sys,csv,math
names=sys.argv[1:] or ['epa','eps','ep1a','ep1b','ep2b','ep2a']
def q(xs,p):
    x=sorted(xs)
    j=(len(x)-1)*p
    lo=math.floor(j)
    return x[lo]+(j-lo)*(x[math.ceil(j)]-x[lo])
def save(name,rows):
    with open(name,'w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
steps=[]
lat=[]
for n in names:
    calls=list(csv.DictReader(open(n+'_sync_calls.csv')))
    recorded=list(csv.DictReader(open(n+'_sync_steps.csv')))
    for d in ('6','7'):
        rows=[r for r in calls if r['device']==d and r['warmup']=='0']
        s=[r for r in recorded if r['device']==d and r['warmup']=='0']
        assert len(s)==(3 if n=='epa' else 10) and sum(int(r['waits'])for r in s)==len(rows)
        for region in ['pre','acl','post']:
            for clock in ['wall','cpu']:
                key=region+'_'+clock
                values=[float(r[key+'_ns'])/1000 for r in rows]
                longest=rows[values.index(max(values))]
                r=dict(run=n,device=d,region=region,clock=clock,calls=len(values),
                    calls_per_step=len(values)/len(s),p50_us=q(values,.5),p95_us=q(values,.95),
                    p99_us=q(values,.99),max_us=max(values),max_step=longest['step'],
                    max_frame=longest['frame'],max_start_ns=longest['start_mono_ns'],
                    mean_ms_per_step=sum(values)/1000/len(s),
                    median_ms_per_step=median(float(x[key+'_ms'])for x in s))
                assert abs(r['mean_ms_per_step']-mean(float(x[key+'_ms'])for x in s))<1e-6
                lat.append(r)
        l=[r for r in rows if int(r["pre_wall_ns"])>=1_000_000]
        entry=dict(run=n,device=d,long_pre=len(l),frames=','.join(sorted(set(r['frame'] for r in l))),
                    waits=len(rows)/len(s))
        for clock in ['cpu','wall']:
            entry['full_'+clock+'_ms']=sum(int(r[p+'_'+clock+'_ns']) for p in ('pre','acl','post') for r in rows)/1e6/len(s)
            entry['frame2_'+clock+'_ms']=sum(int(r['pre_'+clock+'_ns']) for r in rows if r['frame']=='2')/1e6/len(s)
        print(n,d,len(l),entry['frames'],*[round(v,3)for v in list(entry.values())[-4:]])
        steps.append(entry)
save('sync_windows.csv',steps)
save('sync_latency.csv',lat)
