"""Account for nested ATen scopes under forward dispatch. No timing credit."""
import csv,json,tarfile,hashlib,sys
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal
from bisect import bisect_left
from io import StringIO
root=Path(__file__).resolve().parents[1]
pin='78e9222dbdc8091677402881069213dc45f871f331f67a93d52b16c41ac38fe6'
raw=(root/'refs/traces.sha256').read_bytes()
assert hashlib.sha256(raw).hexdigest()==pin
want={path:h for h,path in (r.split('  ',1) for r in raw.decode().splitlines()) if path.endswith('trace_view.json')}
assert len(want)==8
ns=lambda a:round(Decimal(str(a))*1000)
def collect(data):
    ev=json.loads(data)
    groups=defaultdict(list)
    push=defaultdict(list)
    work=defaultdict(list)
    api={}
    for x in ev if isinstance(ev,list) else ev['traceEvents']:
        if x.get('ph')!='X':continue
        ident=(x['pid'],x['tid'])
        if x.get('cat')=='cpu_op' and x['name'].startswith('aten::'):
            a=ns(x['ts'])
            groups[ident].append((a,a+ns(x['dur']),x['name']))
        if x.get('cat')=='enqueue':
            push[ident].append(ns(x['ts']))
            if x['name'] not in ('Enqueue@record_event','Enqueue@wait_event','Enqueue@destroy_event'):
                work[ident].append(ns(x['ts']))
                api[ident,ns(x['ts'])]=x['name']
    counts=Counter()
    for tid,seq in groups.items():
        q=sorted(push[tid])
        tasks=sorted(work[tid])
        stack=[]
        for a,b,name in sorted(seq,key=lambda z:(z[0],-z[1])):
            while stack and stack[-1][1]<=a:stack.pop()
            counts[name,'total']+=1
            idx=(bisect_left(q,a),bisect_left(q,b))
            duplicate=next((x for x in reversed(stack) if x[2]==name and x[1]>=b and x[0]<=a),None)
            if duplicate:
                counts[name,'nested']+=1
                if duplicate[3]==idx:counts[name,'same_enqueues']+=1
            elif idx[0]==idx[1]:
                counts[name,'outer_empty']+=1
            else:
                counts[name,'outer_nonempty']+=1
            ni=(bisect_left(tasks,a),bisect_left(tasks,b))
            if duplicate:
                if ni==duplicate[4]:
                    counts[name,'same_work']+=1
                else:
                    outer=[api[tid,t] for t in tasks[slice(*duplicate[4])]]
                    inner=[api[tid,t] for t in tasks[slice(*ni)]]
                    if name=='aten::div_' and outer==['Enqueue@aclnnInplaceCopy','Enqueue@aclnnInplaceDiv'] and outer[1:]==inner:
                        counts[name,'div_wrapper']+=1
            else:
                counts[name,'outer_work']+=ni[1]-ni[0]
            stack.append((a,b,name,idx,ni))
    return counts
seen={}
with tarfile.open(root/'preview.tgz','r|gz') as tf:
    for m in tf:
        if not m.name.endswith('trace_view.json'):continue
        b=tf.extractfile(m).read()
        assert hashlib.sha256(b).hexdigest()==want.pop(m.name)
        run,rank=m.name.split('/')[:2]
        seen[run,6+int(rank[-1])]=collect(b)
        del b
assert not want
rows=[]
for order,b,s in [('BS','db','ds'),('SB','d2b','d2s')]:
    for d in (6,7):
        u=seen[b,d];v=seen[s,d]
        names=sorted({k[0] for k in set(u)|set(v)})
        for name in names:
            r=dict(order=order,device=d,name=name)
            for field in ['total','nested','same_enqueues','outer_empty','outer_nonempty','same_work','outer_work','div_wrapper']:
                r[field+'_b']=u[name,field];r[field+'_s']=v[name,field]
                r[field+'_delta']=v[name,field]-u[name,field]
            if any(x for k,x in r.items() if k.endswith('_delta')):
                rows.append(r)
        print(order,d,{k:sum(r[k] for r in rows if r['order']==order and r['device']==d)
              for k in rows[0] if k.endswith('_delta')})
buf=StringIO()
w=csv.DictWriter(buf,fieldnames=rows[0],lineterminator='\n')
w.writeheader();w.writerows(rows)
dest=root/'l2/aten.csv'
if '--check' in sys.argv:assert dest.read_bytes()==buf.getvalue().encode()
else:dest.write_bytes(buf.getvalue().encode())
