"""Verify the unmodified two-rank workload and the diagnostic arm assignment."""
from pathlib import Path
import hashlib,json,math,sys
import compare as c
import design
ELF='d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75'
CKPT='a7572a1713b0a4e1a7bc2f9cad78c43952f223c17343ffa083ca6e20f429006e'
def load(p):return json.loads(p.read_bytes())
def review(root,names):
    masks=load(root/'labels.json')
    assert masks==design.protocol() and names==list(masks)[:len(names)]
    fixed={}
    c.ELF=ELF
    outputs=[]
    for n in names:
        c.ARMS[n]='00000'
        c.NAMES[n]=n
        u=c.read_run(root,n,n,'phase',fixed)
        txt=(root/(n+'.log')).read_text(encoding='utf8',errors='replace')
        assert all(x in txt for x in ('POLICY default default 0 6,7','EPOCH_CONF 0',
                    'CHECKPOINT_SIDE 1 AUDIT 1 INTEGRAL 0','ADDR_CONF INPUT 1 AUDIT 0',CKPT,ELF,
                    'SCRATCH_CONF '+str(int(n.endswith('s'))))),n
        assert txt.count("COUNTERS_OK")==txt.count("QMOE_OBSERVER")==2,n
        # Both workers write to one stdout. Confirm the mode per rank in phases.json below.
        for i in range(2):
            p=root/n/f'rank00{i}'
            m=load(p/'metrics.json')
            obs=load(p/'phases.json')
            aux=load(p/'cross.json')
            assert obs['rank']==aux['rank']==i and obs['mode']=='phase'
            assert len(obs['records'])==len(aux['steps'])==60 and obs['skipped']==0 and obs['steps']==60
            assert aux['run']==n and aux['warm']==obs['warmup']==10
            prev=int(n.endswith('s'))
            for j,(d,r,b) in enumerate(zip(aux['steps'],obs['records'],masks[n])):
                a=b if n.endswith('x') else int(n.endswith('s'))
                assert [d[k] for k in ('label','active','previous','step')]==[b,a,prev,j]
                assert [d[k] for k in ('writes','visits','joins','unexpected','fallback','calls','activated')]==[a*28,a*868,a*56,0,0,a*112,a*28]
                prev=a
                points=[d[k] for k in ('before','after','forward','backward','done')]
                assert all(len(s)==16 and s[6]==6 for s in points)
                assert all(t[1]>s[1] and t[9]>s[9] for s,t in zip(points,points[1:])),(n,i,j)
                assert abs((points[1][1]-points[0][1])*1.e-6-r['batch'])<3,(n,i,j)
            ref=fixed.setdefault('loss'+str(i),m['last_loss'])
            assert abs(m['last_loss']-ref)<=.001,(i,m['last_loss'],ref)
            outputs.append(dict(run=n,device=i+6,loss=m['last_loss'],diff=abs(m['last_loss']-ref),
                 active=sum(q['active'] for q in aux['steps']),steps=m['global_steps'],skipped=m['skipped_steps'],
                 input_sha256=hashlib.sha256(json.dumps(m['step_shapes'],sort_keys=True).encode()).hexdigest()))
    return outputs
if __name__=='__main__':
    assert __debug__
    x=review(Path('.'),sys.argv[1:])
    print("CROSS_REVIEW_OK",sys.argv[1:],len(x),flush=True)
    if len(x)==16:c.write_csv(Path('checked.csv'),x)
