"""Audit the prefix policy and compare B/F screening legs."""
from pathlib import Path
import json,sys,re,csv,math
import compare as c
from verify import check
c.ELF='d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75'
CKPT='528f068bd3056b880b0f310bc307ca4a93b4a4d935a525354b4780337dadd49e'
for k in 'bf':
    c.NAMES['sc'+k]='sc'+k
    c.ARMS['sc'+k]='00000'

def leg(name,mode,ref):
    audit=mode=='audit'
    k=name[1] if name.startswith('v') else name[-1]
    data=c.read_run(Path('.'),name,'sc'+k,mode,ref)
    body=Path(name+'.log').read_text(encoding='utf8',errors='replace')
    for line in ('POLICY default default 0 6,7','SCRATCH_CONF 0','EPOCH_CONF 0','RETIRE_CONF 0','FIRST_NODE 0','PRIVATE_CONF 0',f'PREFIX_CONF {int(k=="f")}',
                 f'ADDR_CONF INPUT {int(k!="a")} AUDIT {int(audit)}','EVENT_REUSE 0 PROGRESS 0',
                 f'CHECKPOINT_SIDE {int(k!="a")} AUDIT {int(audit)} INTEGRAL 0','DEMAND 0',
                 c.ELF+'  addr_pkg/torch_npu/lib/libtorch_npu.so'):
        check(line in body,(name,line))
    check(re.search('^'+CKPT+r'  (?:/[^ \r\n]*/)?overlay/checkpoint_scratch\.py$',body,re.M),name)
    if not audit:check(not any(s in body for s in ('NPU_STAGE_HIT ','NPU_CKPT_SIDE {')),name)
    if mode=='short':check('QMOE_OBSERVER' not in body,(name,'observer'))
    return data,body

def hits(name,body):
    flag=name[1]=='f'
    stage=re.findall(r'NPU_STAGE_HIT device=(\d+) bytes=(\d+) mod512=(\d+) free=(\d+) slot=(-?\d+)',body)
    check(len(stage)==body.count('NPU_STAGE_HIT ')==5 and
          all([a,b,d,e]==['1','3009491280','336','1'] and int(f)>=512<<20 for a,b,d,f,e in stage),(name,stage))
    records=[json.loads(x) for x in re.findall(r'NPU_CKPT_SIDE (\{[^{}]+\})',body)]
    check(len(records)==body.count('NPU_CKPT_SIDE ')==2 and {x['rank'] for x in records}=={'0','1'},name)
    for x in sorted(records,key=lambda t:t['rank']):
        d=6+int(x['rank'])
        check(x['enabled'] and x['file'].endswith('/overlay/checkpoint_scratch.py'),x)
        check(x.get('bound_wait',0)+x.get('bound_ready',0)==139,x)
        exp=dict(replay=140,joined=140,ready=140,bound_mark=140,unpack_record=8400,input_record=700,
                 progress_wait=0,progress_record=0)
        exp.update({'integer_'+k: v for k,v in dict(frames=140*flag,demand_activated=140*flag,scratch_write=0,
                      scratch_wait=0,calls=0,join=0,wait=0,retired=0,input=0,reuse=0,epoch_advance=0,
                      epoch_covered=0,unexpected=0,rebind_fallback=0,fallback=0,demand_inactive=0,demand_fallback=0,
                      prefix_unexpected=0, prefix_capacity=0,private_capacity=0, ready=0).items()})
        masks={k:x.get('prefix_'+k+'_mask',0) for k in ('factory1','factory2','write')}
        all_frames=(1<<140)-1
        later=all_frames^((1<<28)-1)
        selected=(masks['factory1'],masks['factory2'],masks['write'])
        cases={(all_frames,all_frames,all_frames):'full',
               (all_frames,later,later):'partial',
               (later,later,later):'fallback'} if flag else {(0,0,0):'off'}
        check(selected in cases,(name,d,masks))
        one,two,writes=(bin(k).count('1') for k in selected)
        marks=x.get('integer_prefix_mark',0)
        check(marks in ({112,140} if flag else {0}) and marks>=one,(d,name,marks,one))
        exp.update({'integer_prefix_'+k:v for k,v in dict(mark=marks,armed=marks,wait=one,join=one,
                    input=one+two,factory=one+two,write=writes).items()})
        for op,val in [('new_zeros.default',two),('ones_like.default',one),('scatter_add_.default',writes)]:
            exp['integer_prefix_op_aten.'+op]=val
        check(all(not v or k in exp for k,v in x.items() if k.startswith('integer_prefix_op_')),x)
        print(name,d,x,flush=True)
        check(all(x.get(k,0)==v for k,v in exp.items()),(name,d,[(k,x.get(k),v)for k,v in exp.items()if x.get(k,0)!=v]))
        check(all(not v or k in exp for k,v in x.items() if k.startswith('integer_op_')),x)
        check(not any(k.startswith('fallback_') and v for k,v in x.items()),x)
        check(x.get('integer_visits',0)>=420*flag,x)
        if not flag:check(not any(k.startswith('integer_') and v for k,v in x.items()),x)
        yield dict(run=name,device=d,stage=5*int(d==7),first=cases[selected],**{k+"_mask":hex(v) for k,v in masks.items()},**exp,
            **{k:x.get(k,0) for k in ['bound_wait','bound_ready','integer_visits','integer_alias']})

def audit():
    sys.path.insert(0,str(Path('validation').resolve()))
    import audit as va
    hitrows=[]; nums=[]; ref={}
    report=dict(elf=c.ELF,ckpt=CKPT,legs={},hits={},numeric={})
    for name in ['vb1','vf','vb2']:
        result,body=leg(name,'audit',ref)
        active=list(hits(name,body))
        hitrows.extend(active)
        report['legs'][name]=result
        report['hits'][name]=active
    for a,b in [('vb1','vb2'),('vb1','vf'),('vb2','vf')]:
        out=report['numeric'][a+'-'+b]={}
        for d in (0,1):
            row,values=va.compare(Path('.'),a,b,d)
            nums.append(row)
            out[str(d)]=values
    c.write_csv(Path('numeric.csv'),nums)
    c.write_csv(Path('hits.csv'),hitrows)
    Path('audit_scratch.json').write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
    print('SCRATCH_AUDIT_OK',len(nums))

runs={'level2':'db df d2f d2b','short':'s1b s1f s2f s2b'}
def check_group(mode):
    times={};ref={}
    for name in runs[mode].split():
        data,log=leg(name,mode,ref)
        if mode=='short':times[name]=100*max(data['rank_seconds'])
    if mode=='short':
        rows=[]
        for i in ('s1','s2'):
            b,s=times[i+'b'],times[i+'f']
            rows.append(dict(order='BF' if i=='s1' else 'FB',b_ms=b,f_ms=s,
                          b_sps=2048000/b,f_sps=2048000/s,gain_pct=100*(b/s-1),saved_ms=b-s))
        c.write_csv(Path('short_prefix.csv'),rows)
        print(rows)
    print('workload OK',mode)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        if mode=='audit':audit()
        else:check_group(mode)
