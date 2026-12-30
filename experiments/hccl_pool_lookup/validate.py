"""Numerical audit, workload and execution checks, then unprofiled screening."""
from pathlib import Path
import sys, re, json, csv
import compare as c
from verify import check
arms={'b':(1,1,0),'l':(1,1,0),'a':(0,0,0)}
c.ELF=json.loads(Path('native/audit.json').read_bytes())['active.so']
for k in arms:
    c.NAMES['ix'+k]='ix'+k
    c.ARMS['ix'+k]='00000'
def leg(name,mode,ref):
    audit=mode=='audit'
    k=name[1] if name.startswith(('v','p')) else name[-1]
    data=c.read_run(Path('.'),name,'ix'+k,mode,ref)
    body=Path(name+'.log').read_text(encoding='utf8',errors='replace')
    for line in ('POLICY default default 0 6,7',f'LOOKUP_CONF {int(k=="l")}',
                 f'ADDR_CONF INPUT {arms[k][1]} AUDIT {int(audit)}','EVENT_REUSE 0 PROGRESS 0',
                 f'CHECKPOINT_SIDE {arms[k][0]} AUDIT {int(audit)} INTEGRAL 0','DEMAND 0',
                 c.ELF+'  index_pkg/torch_npu/lib/libtorch_npu.so'):
        check(line in body,(name,line))
    check(re.search(r'^7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a  (?:/[^ \r\n]*/)?overlay/checkpoint_demand\.py$',body,re.M),name)
    if not audit:check(not any(s in body for s in ('NPU_LOOKUP ','NPU_STAGE_HIT ','NPU_CKPT_SIDE {')),name)
    return data,body

def audit():
    sys.path.insert(0,str(Path('validation').resolve()))
    from common import ARMS
    import audit as va
    ARMS.update(arms)
    va.code=lambda n:n[1]
    hitrows=[]; nums=[]; ref={}
    report=dict(elf=c.ELF,legs={},hits={},numeric={})
    for name in ['vb1','vl','vb2']:
        result,body=leg(name,'audit',ref)
        hits=list(va.activation(name,body))
        report['legs'][name]=result
        vals=re.findall(r'NPU_LOOKUP device=(\d+) on=(\d+) known=(\d+) cached=(\d+) snapshot=(\d+) need=(\d+) free=(\d+)',body)
        print(name,vals,flush=True)
        check(len(vals)==body.count('NPU_LOOKUP ')==5,(name,vals))
        active=int(name=='vl')
        for dev,on,known,cached,decision,need,free in vals:
            check([int(t) for t in (dev,on,known,cached,decision,need)]==[1,active,active,active,1,3009491792] and
                  (512<<20)<=int(free)<3009491280+(1<<30),(name,vals))
        for row in hits:
            row['lookups']=len(vals) if row['device']==7 and active else 0
            row['snapshot_checks']=len(vals) if row['device']==7 else 0
        hitrows.extend(hits)
        report['hits'][name]=hits
    for a,b in [('vb1','vb2'),('vb1','vl'),('vb2','vl')]:
        out=report['numeric'][a+'-'+b]={}
        for d in (0,1):
            row,values=va.compare(Path('.'),a,b,d)
            nums.append(row)
            out[str(d)]=values
    c.write_csv(Path('numeric.csv'),nums)
    c.write_csv(Path('hits.csv'),hitrows)
    Path('audit_index.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('INDEX_AUDIT_OK',len(nums))

runs={'level2':'db dl d2l d2b','inspect':'pb1 pl1 pl2 pb2','short':'s1b s1l s2l s2b'}
def check_group(mode):
    times={};ref={}
    for name in runs[mode].split():
        data,log=leg(name,mode,ref)
        if mode=='short':times[name]=100*max(data['rank_seconds'])
    if mode=='short':
        rows=[]
        for i in ('s1','s2'):
            b,l=times[i+'b'],times[i+'l']
            rows.append(dict(order='BL' if i=='s1' else 'LB',b_ms=b,l_ms=l,
                          b_sps=2048000/b,l_sps=2048000/l,gain_pct=100*(b/l-1),saved_ms=b-l))
        c.write_csv(Path('short_index.csv'),rows)
        print(rows)
    print('workload OK',mode)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode=='audit':audit()
        else:check_group(mode)
