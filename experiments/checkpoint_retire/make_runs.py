"""Prepare private retirement experiment launchers from the verified epoch scripts."""
from pathlib import Path as P
import ast
import hashlib
import sys
here=P(__file__).resolve().parent
src=P(sys.argv[1]).resolve() if len(sys.argv)>1 else here.parent/'Qwen3-MoE-Infra67-epoch'
ckpt='09040d6d94e3739ffef30763c009db80c18ae10e5340cdb1347623d0e2c28c71'
def get(n):
    return (src/n).read_bytes().decode('utf8')
def save(n,txt):
    q=here/n
    q.parent.mkdir(parents=True,exist_ok=True)
    b=txt.encode('utf8')
    if n.endswith('.py'):ast.parse(txt)
    assert not q.exists() or q.read_bytes()==b,n
    q.write_bytes(b)
    print(hashlib.sha256(b).hexdigest(),n)
def convert(n,pairs):
    data=get(n)
    for before,after in pairs:
        if before not in data:raise ValueError((n,before))
        data=data.replace(before,after)
    save(n,data)
for k in 'bsu':
    data=get('variant-sc'+('s' if k=='u' else k)+'.sh')
    save('variant-sc'+k+'.sh',data.replace('sha256sum -c scratch.sha256',
        'export TORCH_NPU_CKPT_RETIRE='+str(int(k=='u'))+'\necho "RETIRE_CONF $TORCH_NPU_CKPT_RETIRE"\nsha256sum -c scratch.sha256'))
convert('guard.sh',[('q67scratch-vLnlhH','q67epoch-sGaTc6'),('b s t','b s u'),('EPOCH_GUARD_OK','RETIRE_GUARD_OK')])
convert('audit.sh',[('vt:sct','vu:scu')])
convert('sample.sh',[('ds dt d2t d2s','ds du d2u d2s'),('ds dt d2s d2t','ds du d2s d2u')])
convert('pmu.sh',[('m1s m1t m2t m2s','m1s m1u m2u m2s')])
convert('short.sh',[('s1t:sct','s1u:scu'),('s2t:sct','s2u:scu')])
convert('series.sh',[('q67scratch-vLnlhH','q67epoch-sGaTc6'),('test ! -e STOP\ntest "$(cat ../',
  'test ! -e STOP\ntest "$(basename "$PWD")" = q67retire-ldCZkG\ntest "$(cat ../q67slot-EOaYCo/finish.status)" = 0\ntest "$(cat ../')])
convert('test_short.sh',[('refs/screen_epoch','refs/screen_retire'),('pinned.sha256','local.sha256 scratch.sha256')])
convert('rescreen/clean.py',[("order='st' if i==1 else 'ts'","order='su' if i==1 else 'us'"),("values['t']","values['u']"),('t_ms=s','u_ms=s'),('t_sps=','u_sps=')])
convert('cpu.py',[
 ('"m1t","m2t"','"m1u","m2u"'),('"EPOCH_CONF "+str(int(n[-1]==\'t\'))','"EPOCH_CONF 0","RETIRE_CONF "+str(int(n[-1]==\'u\'))'),
 ('v["epoch"]==str(int(n[-1]==\'t\'))','v["epoch"]=="0"'),('("s","t")','("s","u")'),('key+"_t"','key+"_u"'),
 ('"cpu_ms_t"','"cpu_ms_u"')])
convert('validate.py',[
 ('compare S/T','compare S/U'),('a7572a1713b0a4e1a7bc2f9cad78c43952f223c17343ffa083ca6e20f429006e',ckpt),
 ("'abst'","'bsu'"),('k in "st"','k in "su"'),('f\'EPOCH_CONF {int(k=="t")}\'','\'EPOCH_CONF 0\',f\'RETIRE_CONF {int(k=="u")}\''),
 ("name[1] in 'st'","name[1] in 'su'"),("epoch=name[1]=='t'","retire=name[1]=='u'"),
 ('wait=0 if epoch else 140','wait=140,retired=140*retire'),('140*epoch','0'),
 ("'vt'","'vu'"),('ds dt d2t d2s','ds du d2u d2s'),('s1s s1t s2t s2s','s1s s1u s2u s2s'),
 ("times[i+'t']","times[i+'u']"),("order='ST' if i=='s1' else 'TS'","order='SU' if i=='s1' else 'US'"),('t_ms=s','u_ms=s'),('t_sps=','u_sps='),
 ('short_epoch.csv','short_retire.csv'),("    for a,b in [('vs1',",'''    for rank in range(2):
        visits=[report['hits'][k][rank]['integer_visits'] for k in ('vs1','vu','vs2')]
        check(visits[0]==visits[2]==5180 and visits[1]<visits[0],visits)
    for a,b in [('vs1',''')])
