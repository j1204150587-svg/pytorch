"""Evaluate a timing hypothesis on original D+R traces without changing any workload."""
import argparse, bisect, collections, csv, hashlib, io, statistics, sys, tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'Qwen3-MoE-Infra67-prefix'
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def test(cond,*error):
    if not cond:raise RuntimeError(*error)

HASH='c8149c1b8f862f664a2abb0b9e05d5a3667499b809b76b460920faeebc49c13e'
LIST='34c3c70352ff091886340647c1529b3e3d74fab6b9c015d57f72f8549549680f'
def traces():
    test(digest(BASE/'refs/traces.sha256')==LIST,'manifest')
    test(digest(BASE/'preview.tgz')==HASH,'data')
    refs={n:h for h,n in (line.split() for line in (BASE/'refs/traces.sha256').read_text().splitlines())}
    from ingest import Trace
    with tarfile.open(BASE/'preview.tgz') as t:
        for f in t:
            k=f.name.removeprefix('./')
            if k.endswith('trace_view.json') and k.split('/')[0] in ('db','d2b'):
                raw=t.extractfile(f).read()
                test(hashlib.sha256(raw).hexdigest()==refs[k],'content',k)
                yield k.split('/')[0],int(k.split('/')[1][-1])+6,Trace(raw)
def matrix(x):
    return 'matmul' in x.n.lower()
def span(a,b,delta=0):
    return max(0,min(a.b,b.b-delta)-max(a.a,b.a-delta))
def row(t,r,d,s,rows,raw):
    p=t.by_step[s]
    def calc(stream):
        return [x for x in p if x.sid==stream and t.hw[x][1].startswith(('AI_', 'MIX_', 'KERNEL'))]
    m,u=calc(47),calc(43)
    g=[i for i,x in enumerate(m) if 'GroupedMatmul' in x.n]
    test(len(g)==168 and len(u)==28*96,'card step',r,d,s,len(g),len(u))
    q=lambda x:t.link(x)[0]
    tid=q(u[0]).sid
    ev=[x for x in p if x.n in ('EVENT_RECORD','EVENT_WAIT') and q(x).key in t.functional
          and q(x).sid==tid]
    marks,joins=[[x for x in ev if x.sid==47 and x.n==name] for name in ('EVENT_RECORD','EVENT_WAIT')]
    test(len(marks)==len(joins)==28,'event slots',len(marks),len(joins))
    start=g[56]-9
    unpack=t.protections[tid]
    for i in range(1,27):
        # Earlier release of generation i+1, based on last unpacked value of i-1.
        a=start+i*173
        prev,main=m[a-173:a],m[a:a+173]
        side=u[96*(i+1):96*(i+2)]
        test(matrix(main[21]) and matrix(main[22]) and 'ScatterElementsV2' in side[81].n,
             'bad landmarks',i)
        test(g[56+4*i]==a+9 and g[56+4*i+4]==a+173+9,'wrong stride',i)
        test(joins[i-1].b<=prev[0].a and prev[-1].b<=marks[i].a and marks[i].b<=joins[i].a
             and joins[i].b<=main[0].a and side[-1].b<=joins[i+1].b,'gates',i)
        test(q(joins[i]).b<=q(main[0]).a and q(main[-1]).b<=q(marks[i+1]).a,'host',i)
        old=[x for x in unpack if q(joins[i-1]).b<=x.a<q(marks[i]).a]
        test(len(old)==60,'saved input guards',i,len(old))
        release=bisect.bisect_left([q(x).a for x in prev],old[-1].b)
        test(0<release<len(prev) and q(prev[release-1]).b<=old[-1].a,'release order',i)
        tested=marks[i].b-prev[release-1].b
        avail=prev[release-1].b-u[(i+1)*96-1].b
        old_delta=side[0].a-marks[i].b
        aic=[x for x in prev+main if matrix(x)]
        bmm=[x for x in side if matrix(x)]
        test(len(bmm)==9 and bmm[-2:]==[side[87],side[92]],'matrix',len(bmm))
        tag=dict(run=r,device=d,step=s,pair=i+1)
        raw.append(dict(**tag,thread=tid,release_slot=release,last_record_ns=old[-1].b,
                      before=prev[release-1].task,before_cid=q(prev[release-1]).key,mark_task=marks[i].task,
                      mark_cid=q(marks[i]).key,mark_ns=marks[i].b,aux_task=side[0].task,aux_ns=side[0].a,
                      main_start_ns=main[0].a,scatter=side[81].task,main_gmm=main[21].task,
                      earlier_us=tested/1e3,old_delta_us=old_delta/1e3,available_us=avail/1e3))
        test(q(main[0])==q(main[1])!=q(main[2])==q(main[3])!=q(main[4]),'enqueue batch')
        for label,mode in [('D',0),('ready',old_delta),('last',tested),
                           ('first_return',side[0].a-main[1].b),('both_returns',side[0].a-main[3].b),
                           ('node_exit',side[0].a-main[4].b)]:
            delta=min(mode,side[0].a-u[(i+1)*96-1].b)
            before=sum(span(x,y,delta) for x in aic for y in bmm[:-2])
            after=sum(span(x,y,delta) for x in aic for y in bmm[-2:])
            overlap=sum(span(x,side[81],delta) for x in main[21:23])
            rows.append(dict(**tag,mode=label,advance_ms=delta/1e6,scatter_cover_ms=overlap/1e6,
                              first_conflict_ms=before/1e6,last_conflict_ms=after/1e6,
                              matrix_overlap_ms=(before+after)/1e6,
                              other_scatter_matrix_ms=(sum(span(x,side[81],delta) for x in aic)-overlap)/1e6))
def output(folder,name,rows):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=tuple(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data=stream.getvalue().encode()
    if folder is None:test((ROOT/name).read_bytes()==data,'output',name)
    else:(folder/name).write_bytes(data)
def run(folder):
    test(digest(BASE/'l2/ingest.py')=='4ca50490578a00dd72f7c37d5cb2e92d1813434157c16add613ab20635650343','reader')
    sys.path.insert(0,str(BASE/'l2'))
    raw,rows,summary=[],[],[]
    for r,d,t in traces():
        for s in (4,5,6):row(t,r,d,s,rows,raw)
        for label in ('D','ready','last','first_return','both_returns','node_exit'):
            sample=[x for x in rows if x['mode']==label and x['run']==r and x['device']==d]
            test(len(sample)==78,'rows',r,d,label)
            summary.append(dict(run=r,device=d,mode=label,n=len(sample),
                            **{k:round(sum(x[k] for x in sample)/3,6) for k in sample[0] if k.endswith('_ms')}))
        del t
    test(len(raw)==312 and len(summary)==24,'coverage')
    for name,items in [('summary.csv',summary),('model.csv',rows),('anchors.csv',raw)]:output(folder,name,items)
    print(collections.Counter(x['release_slot'] for x in raw))
    for field in ['earlier_us','old_delta_us','available_us']:
        v=[x[field] for x in raw]
        print(field,min(v),statistics.median(v),max(v))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    run(None if p.parse_args().check else ROOT)
