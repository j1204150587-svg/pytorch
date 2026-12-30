"""Select each direction's FIRST complete pair without predeclared host interference."""
from pathlib import Path
from datetime import datetime
import json,csv,sys,subprocess,io,time
sys.path.insert(0,str(Path('.').resolve()))
from validate import leg
from verify import check
check(__debug__, 'run without -O')
root=Path('.')
folder=Path('confirm')
live=sys.argv[1:]==['--run']
check(live or sys.argv[1:]==['--check'],'use --run or --check')
if live:
    import fcntl
    lock=Path('batch_addr.sh').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check(all(Path(n+'.status').read_text().strip()=='0' for n in ('setup','guard','audit')),'screen prerequisites')
    check(Path('audit_scratch.json').is_file() and (root/'health.csv').is_file(),'missing audit or watch')
def frozen():
    check(not (root/'STOP').exists() and not (root/'watch.done').exists(),'stopped')
    subprocess.run(['sha256sum','--quiet','-c','scratch.sha256','protocol.sha256',
                    'frozen.sha256','confirm/short.sha256'], check=True)
if live:
    frozen()
ref={}
times={}
rows=[]
attempts=[]
selected=[]
anchors=folder/'times.json'
if anchors.exists():
    times=json.loads(anchors.read_bytes())
def persist():
    t=folder/'times.json.tmp'
    t.write_bytes((json.dumps(times,indent=2)+'\n').encode())
    t.replace(anchors)
def sample(n):
    data,_=leg(n,'short',ref)
    good=True
    for rank,dur in enumerate(data['rank_seconds']):
        m=root/n/f'rank00{rank}'/'metrics.json'
        key=n+'-'+str(rank)
        if live:
            times.setdefault(key,m.stat().st_mtime)
            check(times[key]==m.stat().st_mtime,key)
        end=times[key]
        start=end-dur
        rr=[]
        with open('health.csv',encoding='utf8') as fp:
            for r in csv.DictReader(fp):
                if r.get('run')!=n or r.get('worker')!=str(rank):continue
                stamp=datetime.strptime(r['local_time'],'%Y-%m-%dT%H:%M:%S%z').timestamp()
                if start+5<=stamp<=end-5 and r.get('kernel_ticks'):rr.append(r)
        if len(rr)<4:
            rows.append(dict(run=n,device=rank+6,seconds=dur,end=end,n=len(rr),first='',last='',
                     faults='',read_bytes='',D='',min_free_node6_mib='',excluded_rank=1))
            good=False
            continue
        check(len({r["pid"] for r in rr})==1,(key,len(rr)))
        for k in ('major_faults','io_read'):
            check(all(int(b[k])>=int(a[k]) for a,b in zip(rr,rr[1:])),(n,k))
        faults,read=(int(rr[-1][k])-int(rr[0][k]) for k in ('major_faults','io_read'))
        polluted=faults>=50 and read>=1048576
        good=good and not polluted
        rows.append(dict(run=n,device=rank+6,seconds=dur,end=end,n=len(rr),first=rr[0]['local_time'],
             last=rr[-1]['local_time'],faults=faults,read_bytes=read,D=sum(r['state']=='D'for r in rr),
             min_free_node6_mib=min(int(r['node6_free_kb']) for r in rr)//1024,excluded_rank=int(polluted)))
    return good,max(data['rank_seconds'])*100
def measure(i,trial):
    prefix='xyz'[trial]+str(i)
    order='bs' if i==1 else 'sb'
    names=[prefix+k for k in order]
    if live and not all(Path(n+'.exit').exists() for n in names):
        check(not any(Path(n).exists() or any(root.glob(n+'.*')) for n in names),names)
        frozen()
        subprocess.run(['bash','batch_addr.sh']+[n+':sc'+n[-1]+':short' for n in names],check=True)
        frozen()
    values={n[-1]:sample(n) for n in names}
    if live:persist()
    good=all(t[0] for t in values.values())
    b,s=values['b'][1],values['s'][1]
    rec=dict(order=order.upper(),prefix=prefix,trial=trial,accepted=int(good),b_ms=b,s_ms=s,
             b_sps=2048000/b,s_sps=2048000/s,gain_pct=100*(b/s-1),saved_ms=b-s)
    print(rec,flush=True)
    attempts.append(rec)
    return rec
def output(name,rs):
    data=io.StringIO()
    w=csv.DictWriter(data,fieldnames=rs[0],lineterminator='\n')
    w.writeheader();w.writerows(rs)
    path=folder/name
    content=data.getvalue().encode()
    if path.exists() or not live:check(path.read_bytes()==content,name)
    else:
        with path.open('xb') as f:f.write(content)
first={i:measure(i,0) for i in (1,2)}
for i in (1,2):
    r=first[i]
    for trial in (1,2):
        if r['accepted']:break
        if live and not Path('xyz'[trial]+str(i)+'b.exit').exists():
            time.sleep(25)
        r=measure(i,trial)
    if r['accepted']:selected.append(r)
names={a['prefix']+k for a in attempts for k in 'bs'}
check({p.stem for p in root.glob('[xyz][12][bs].exit')}==names,'unexpected or missing short attempts')
check(set(times)=={n+'-'+str(i) for n in names for i in (0,1)},'unexpected short anchors')
output('windows.csv',rows)
output('attempts.csv',attempts)
check(len(selected)==2,'no complete healthy pairs')
output('selected.csv',selected)
print('BS_SHORT_OK',len(attempts))
print('short_timing_pass',all(r['gain_pct']>.2 for r in selected))
