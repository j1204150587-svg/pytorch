"""Within-step comparison of naturally varying replay entry delays. No shared denominators."""
import argparse,csv,io,tarfile,statistics as st,hashlib
from collections import defaultdict
from decimal import Decimal
from typing import NamedTuple
from alignment import ROOT,digest,test,output,span,LIST,HASH
SOURCES="""
firstnode b8edf02ff04c7e9b5edd3d0148d3e918aaa0529c77d2747a289c31ba5e0321b8 5ace52dcf64a94d998c8b9c63046791fe48741805d83920fd5c34095994d3a50
index 0239ec7cff0344a52446d2171059c89e3f60f047b6f55360a8f328b5dfa7ca01 ad9a0bdf7c40225820b126d50002ce30489583d137f199e3d5297d237fdcb6d0
private 1c8107d09996d635f12fd8ccde6cd68ff4dc99f9f9440b9db43b2b6b5de5e7e4 dc71b6b88a35e653d45d1b2f2b767ddb565a5156f836d0186d9b3f34f9c4bda0
residue 827b2b8d8756d704a65b069e5c9090826263c7ca66c165d35bf05ddd1ddef78c 39ff20eb9439c67b6a4e9b87086d6a6855a08b6eb0277f77d62969b1b9400b14
scratch 78e9222dbdc8091677402881069213dc45f871f331f67a93d52b16c41ac38fe6 dda78afb9d254d3a5bab86c284a0438808d121211b227745bef9f904b737fedc
""".strip().splitlines()+[f"prefix {LIST} {HASH}"]
class Op(NamedTuple):
    a:int
    b:int
    name:str
    task:int
def traces():
    for spec in SOURCES:
        k,check,arc=spec.split()
        base=ROOT.with_name('Qwen3-MoE-Infra67-'+k)
        manifest=base/'refs/traces.sha256'
        source=base/'preview.tgz'
        test(digest(manifest)==check and digest(source)==arc,k)
        refs={n:h for h,n in (line.split() for line in manifest.read_text().splitlines())}
        with tarfile.open(source) as t:
            for f in t:
                name=f.name.removeprefix('./')
                leg,rank=name.split('/')[:2]
                if leg not in (('dn','d2n','db','d2b') if k=='firstnode' else ('db','d2b')):continue
                if not name.endswith('kernel_details.csv'):continue
                raw=t.extractfile(f).read()
                test(hashlib.sha256(raw).hexdigest()==refs[name],name)
                data=defaultdict(list)
                dev=int(rank[-1])+6
                for x in csv.DictReader(io.TextIOWrapper(io.BytesIO(raw),encoding='utf-8-sig')):
                    if x['Stream ID'] not in ('43','47'):continue
                    t0=int(Decimal(x['Start Time(us)'])*1000)
                    test(int(x['Device_id'])==dev,'device')
                    op=Op(t0,t0+int(Decimal(x['Duration(us)'])*1000),x['Type'],int(x['Task ID']))
                    data[int(x['Step Id'])+1,int(x['Stream ID'])].append(op)
                for step in (4,5,6):
                    yield k,leg,dev,step,data[step,47],data[step,43]
def union(ops):
    last=total=0
    for x in sorted(ops):
        total+=max(0,x.b-max(x.a,last))
        last=max(x.b,last)
    return total/1e6
def windows(k,leg,dev,step,m,s):
    g=[j for j,x in enumerate(m) if x.name=='GroupedMatmul']
    test(len(g)==168 and len(s)==2688,'counts',k,leg,dev,step,len(g),len(s))
    out=[]
    for i in range(27):
        off=g[56+4*i]-9
        a,b=m[off:off+173],s[(i+1)*96:(i+2)*96]
        test(a[0].name=='BroadcastTo' and g[60+4*i]==off+182 and b[81].name=='ScatterElementsV2','offset',k,i)
        test(a[21].name==a[22].name=='GroupedMatmul' and b[0].name=='Cast','task')
        gap=(b[0].a-a[0].a)/1e6
        cover=sum(span(x,b[81]) for x in a[21:23])/1e6
        matrices=lambda seq:[x for x in seq if 'matmul' in x.name.lower()]
        matrix=sum(span(x,y) for x in matrices(a) for y in matrices(b))/1e6
        out.append(dict(group=k,run=leg,device=dev,step=step,frame=i+1,main=a[0].task,aux=b[0].task,
                        delay_ms=gap,head_end_ms=(a[1].b-a[0].a)/1e6,exit_ms=(a[4].b-a[0].a)/1e6,
                        scatter_ms=cover,shared_ms=matrix,total_ms=union(a+b)))
    return out
def run(folder):
    rows=[];summary=[]
    for args in traces():
        batch=windows(*args)
        rows.extend(batch)
        med={k:st.median(r[k] for r in batch) for k in ('total_ms','shared_ms','scatter_ms')}
        for r in batch:
            r.update({k+'_vs_step_median':round(r[k]-v,7) for k,v in med.items()})
    test(len(rows)==13*6*27,len(rows))
    for k in sorted(set(x['group'] for x in rows)):
        for arm in ('b','n') if k=='firstnode' else ('b',):
            data=[x for x in rows if x['group']==k and x['run'].endswith(arm)]
            for bin_name,f in [('all',lambda r:True),('early',lambda r:r['delay_ms']<0.8),
                     ('mid',lambda r:0.8<=r['delay_ms']<1.1),
                     ('near',lambda r:1.1<=r['delay_ms']<1.5),
                     ('late',lambda r:r['delay_ms']>=1.5)]:
                sample=[x for x in data if f(x)]
                if not sample:continue
                stats={key:round(st.mean(x[key] for x in sample),6) for key in data[0] if '_ms' in key}
                summary.append(dict(group=k,arm=arm,window=bin_name,n=len(sample),**stats))
    for r in summary:
        if r['window'] in ('all','near'):print(r['group'],r['arm'],r['window'],r['n'],r['delay_ms'],r['total_ms'],r['total_ms_vs_step_median'],r['scatter_ms'],r['shared_ms'])
    output(folder,'observed.csv',rows)
    output(folder,'buckets.csv',summary)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    run(None if parser.parse_args().check else ROOT)
