"""Map measured Level0 device free gaps to ALL overlapping host input scopes."""
from pathlib import Path
from decimal import Decimal
import csv,hashlib,json,sys,tarfile,io
def ns(x):return round(Decimal(str(x))*1000)
rows=list(csv.DictReader(open("level0_gaps.csv")))
gaps={}
for row in rows:
    if float(row['ms'])>100:
        gaps.setdefault((row['run'],'rank00'+str(int(row['device'])-6)),[]).append(row)
expect={p:d for d,p in [l.split('  ',1) for l in Path('evidence/traces.sha256').read_text().splitlines()]}
result=[]
with tarfile.open('traces.tgz','r|gz') as f:
    for m in f:
        key=tuple(m.name.split('/')[:2])
        if key not in gaps or not m.name.endswith('/trace_view.json'):continue
        raw=f.extractfile(m).read()
        assert hashlib.sha256(raw).hexdigest()==expect[m.name]
        t=json.loads(raw)
        del raw
        if type(t)==dict:t=t['traceEvents']
        anchors={}
        for e in t:
            name=e.get('name','')
            if e.get('ph')=='X' and (name.startswith('ProfilerStep#') or name=='jagged_input_and_h2d'):
                a=ns(e['ts']);b=a+ns(e['dur'])
                anchors.setdefault(name,[]).append((a,b))
        del t
        for row in gaps.pop(key):
            a=int(row['start_ns']);b=a+round(float(row['ms'])*1e6)
            matches=[]
            for u,v in anchors['jagged_input_and_h2d']:
                length=min(v,b)-max(u,a)
                if length>0:
                    steps=[int(k.split('#')[1])+1 for k,spans in anchors.items() if k.startswith('ProfilerStep#') and any(x<=u<y for x,y in spans)]
                    matches.append((u,v,length,steps))
            [(u,v,length,[h])]=matches
            result.append(dict(run=row['run'],device=row['device'],stage_step=row['step'],host_step=h,
                               free_begin_ns=a,free_end_ns=b,scope_begin_ns=u,scope_end_ns=v,intersection_ms=length/1e6))
assert not gaps
s=io.StringIO()
w=csv.DictWriter(s,fieldnames=list(result[0]),lineterminator='\n')
w.writeheader()
w.writerows(result)
out=Path('phase_edges.csv')
if '--check' in sys.argv:assert out.read_bytes()==s.getvalue().encode()
else:out.write_bytes(s.getvalue().encode())
print(len(result),'large gaps',[(r['run'], r['device'],r['stage_step'],r['host_step'])for r in result if int(r['stage_step'])!=r['host_step']])
