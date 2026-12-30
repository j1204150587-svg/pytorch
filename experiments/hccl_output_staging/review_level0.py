"""Local replay of the independent diagnostic only. Use a freshly verified evidence directory."""
from pathlib import Path
from decimal import Decimal
import json,tarfile,csv,hashlib
from collections import defaultdict
import statistics as st
root=Path('evidence')
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def ns(x):return round(Decimal(str(x))*1000)
def merge(vals):
    out=[]
    for a,b in sorted(vals):
        if out and a<=out[-1][1]:
            out[-1]=(out[-1][0],max(b,out[-1][1]))
        elif a<b:out.append((a,b))
    return out
def clip(items,win):
    return [(max(a,win[0]),min(b,win[1])) for a,b in items if a<win[1] and b>win[0]]
def length(items):
    return sum(b-a for a,b in items)
def write(name,data):
    with Path(name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def process(key,raw,names,records,largest):
    x=json.loads(raw)
    if isinstance(x,dict):x=x['traceEvents']
    proc={i['pid']:i['args']['name'] for i in x if i.get('name')=='process_name'}
    by=defaultdict(list)
    for item in x:
        if item.get('ph')!='X':continue
        name=item['name']
        if name.startswith('ProfilerStep#') or name in labels:tag=name
        elif proc.get(item['pid'])=='Overlap Analysis' and name=='Free':tag='free'
        elif proc.get(item['pid'])=='Communication' and name.startswith('hcom_allGather__'):tag='allgather'
        else:continue
        a=ns(item['ts'])
        by[tag].append((a,a+ns(item['dur'])))
    p,= (root/key[0]/key[1]).rglob('step_trace_time.csv')
    for line in table(p):
        num=int(line['Step'])
        rawrow=names[key][num+1]
        w,=by['ProfilerStep#'+str(num)]
        start=w[0]+ns(line['Preparing'])
        end=start+ns(line['Stage'])
        gaps=clip(merge(by['free']),(start,end))
        r=dict(rawrow,begin_ns=start,delta_ns=length(gaps)-ns(line['Free']))
        assert abs(r['delta_ns'])<2000 and abs(float(r['free_ms'])-float(line['Free'])/1000)<1e-6
        for k in labels+['allgather']:
            r[k+'_ms']=sum(length(clip(gaps,v)) for v in merge(by[k]))/1e6
        for a,b in gaps:
            if b-a>=1_000_000:
                q={k:sum(length(clip([(a,b)],v)) for v in merge(by[k]))/1e6 for k in labels+['allgather']}
                largest.append(dict(run=key[0],device=r['device'],step=r['step'],start_ns=a,ms=(b-a)/1e6,**q))
        records.append(r)
labels=['jagged_input_and_h2d','sharded_lookup','ranking_forward_and_loss','ranking_backward','optimizer_step']
targets=defaultdict(dict)
for row in table(root/'diag_bj_level0_steps.csv'):
    k=row['run'],'rank00'+str(int(row['device'])-6)
    targets[k][int(row['step'])]=row
manifest={f:h for h,f in (l.split('  ',1) for l in (root/'traces.sha256').read_text().splitlines())}
records=[];largest=[];seen=set()
with tarfile.open('traces.tgz','r|gz') as t:
    for m in t:
        k=tuple(m.name.split('/')[:2])
        if k in targets and m.name.endswith('/trace_view.json'):
            b=t.extractfile(m).read()
            assert hashlib.sha256(b).hexdigest()==manifest[m.name] and k not in seen
            seen.add(k)
            process(k,b,targets,records,largest)
            del b
assert len(records)==24 and len(seen)==len(targets)==8
write('level0_detail.csv',records)
write('level0_gaps.csv',sorted(largest,key=lambda r:-r['ms']))
for k in sorted({(r['arm'],r['device']) for r in records}):
    q=[r for r in records if (r['arm'],r['device'])==k]
    print(*k,'Step 4, 5-6, input, lookup, AG',
          st.mean(float(r['free_ms']) for r in q if r['step']=='4'),
          st.mean(float(r['free_ms']) for r in q if r['step']!='4'),
          *(st.mean(r[x+'_ms'] for r in q) for x in (labels[0],labels[1],'allgather')))
print('max abs delta ns',max(abs(r['delta_ns']) for r in records))
