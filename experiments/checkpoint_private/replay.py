"""Verify both archives before executing any of their pinned local reducers."""
import argparse
import csv
import json
import hashlib
import sys
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent
def h(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def require(b,*why):
    if not b:raise ValueError(*why)
def inventory(p):
    rows=[s.split('  ',1) for s in p.read_text(encoding="utf8").splitlines()]
    d={name:val for val,name in rows}
    require(len(rows)==len(d),'duplicate path',p)
    return d
def check(root,pin):
    require(__debug__ and h(root/'unpack_verified.py')=='d15f2c3e1f9bc19d47ea335f2f7b55f40610579be8bdaf06aa2e936b67a8c18d','unpacker pin')
    sys.path.insert(0,str(root))
    from unpack_verified import unpack
    with TemporaryDirectory() as td:
        out=Path(td)/'run'
        report=unpack(root,out,pin=pin)
        pack=json.loads((out/'pack_report.json').read_bytes())
        runs=pack['runs']
        from pack_recovery import verify
        require(h(root/'pack_recovery.py')==h(out/'pack_recovery.py'),'recovery differs')
        verify(out,pack)
        base={'gb','gp','vb1','vp','vb2','db','dp','d2p','d2b'}
        timed={x for x in runs if re.fullmatch('[stu][12][bp]',x)}
        audits=set()
        registered=set()
        groups=[]
        diagnostic=set()
        for g in ('bp','direct','solo','dp'):
            m=out/f'paired_{g}.json'
            if not m.exists():continue
            require(g=='bp' or 'bp' in groups, 'incremental run missing')
            groups.append(g)
            if g=='direct':audits.update(('va1','va2','vp2'))
            if g in ('solo','dp'):
                k='o' if g=='solo' else 'd'
                audits.update('v'+k+i for i in ('1','2'))
            for source in [m,out/f'diag_{g}_level0.json']:
                if not source.exists():continue
                if m!=source:diagnostic.add(g)
                state=json.loads(source.read_bytes())
                header=state if m==source else state["binding"]
                require(header["group"]==g,"wrong group",g)
                for row in state["attempts"]:
                    for n in row["names"]:
                        require(n not in registered, 'duplicate leg',n)
                        if row['status']=='accepted':
                            require(n in runs,'missing accepted leg',n)
                        if n in runs:registered.add(n)
        require(set(runs)==base|timed|audits|registered,'unexpected legs',set(runs)^(base|timed|audits|registered))
        for n in runs:
            for ext in ('.before','.after'):
                text=(out/(n+ext)).read_text(encoding='utf8')
                require(text.count('No process in device')==2 and 'DEVICE_BUSY' not in text,n,ext)
                for j in (0,1):
                    require(re.search(rf'^\s*3\s+{j}\s+{j+6}\s+{j+6}\s+Ascend910',text,re.M),n,j)
            log=(out/(n+'.devices')).read_text(encoding='utf8')
            procs=re.findall(r'^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\S+)',log,re.M)
            parents={p for p,_,cmd in procs if cmd in ('pt_elastic','torchrun')}
            workers={p for p,par,cmd in procs if par in parents and cmd.startswith('python')}
            require(len(workers)==2 and workers==set(re.findall(r'Process id:\s*(\d+)',log)) and 'sampling failed' not in log,n,workers)
        for k in ('b','p'):
            raw=(out/f'g{k}.log').read_bytes()
            require(all(raw.count(f'PRIVATE_GUARD_OK rank={r} arm={k}'.encode())==1 for r in (0,1)),k)
        for path,pin in [('scratch.sha256','e6ff20721e2aec5b019f3bd7dbbdd268a44495d857b1f902ceda5f44b43a14b2'),
                         ('protocol.sha256','15d0f4a9d93a6b043dfc1da394ce12e6514c023adf952e163de1e1c6f89f8a0a'),
                         ('local.sha256','5b1c5eb4b37ba48b9a71e55aff2b262400efba37b7e981f452668adbfa1228c3'),
                         ('frozen.sha256','9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420'),
                         ('rescreen/input.sha256','de300a160554afd34f8c4df343e6b4ef06a37e503add0edb61bb7ba64bd9275d'),
                         ('confirm/input.sha256','20fa5ed387ade798111fc16318f6ec854ca7835538c58e9d37fa052a59ce0b22')]:
            require(h(out/path)==pin,path)
            for f,v in inventory(out/path).items():
                if (out/f).is_file():require(h(out/f)==v,f)
                else:require((f+': OK').encode() in (out/'refs/final_check.log').read_bytes(),f)
                if (root/f).is_file():require(h(root/f)==v,f)
        small=inventory(out/'results.sha256')
        raw=inventory(out/'traces.sha256')
        l2=inventory(out/'refs/traces.sha256')
        require(len(l2)==24 and all((small|raw).get(f)==v for f,v in l2.items()),'trace inventory')
        require(h(root/'refs/traces.sha256')==h(out/'refs/traces.sha256'),'local trace list')
        require((h(root/'preview.tgz')+'  preview.tgz').encode() in (out/'sample.out').read_bytes(),'preview')
        def run(script,*args):
            result=subprocess.run([sys.executable,'-I','-B','-X','utf8','-c',
                "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));sys.argv=sys.argv[1:];sys.path.insert(0,'confirm') if sys.argv[0].startswith('confirm/') else None;runpy.run_path(sys.argv[0],run_name='__main__')",
                str(out),script,*args],cwd=out,capture_output=True)
            if result.returncode:raise ValueError(result.stderr.decode('utf8','replace'))
        expected={f:(out/f).read_bytes() for f in ('numeric.csv','hits.csv','audit_scratch.json')}
        run('validate.py','audit','level2')
        for k,old in expected.items():
            new=(out/k).read_bytes()
            if k=='hits.csv':require(new==old,k)
            elif k=='numeric.csv':
                A,B=[list(csv.DictReader(x.decode().splitlines())) for x in (old,new)]
                require(len(A)==len(B)==6,k)
                for a,b in zip(A,B):
                    for i in a:
                        require(a[i]==b[i] or (i in ('grad','logits','updated','dense','lookup') and
                                abs(float(a[i])-float(b[i]))<1e-18),(k,i))
            elif k=='audit_scratch.json':
                require(json.loads(new)==json.loads(old),k)
            require(old==(root/k).read_bytes(),k)
            # Preserve the actual byte ordering of the original signed inputs
            # for subsequent independent manifest checks in this scratch tree.
            if old!=new:
                (out/k).write_bytes(old)
        if timed:
            require(json.loads((out/'refs/private_check.json').read_bytes())['structural_pass'],'unexpected timing')
            before=h(out/'short_private.csv')
            run('validate.py','short')
            require(h(out/'short_private.csv')==before,'timing mismatch')
            run('rescreen/clean.py','--check')
            trials=list(csv.DictReader((out/'rescreen/attempts.csv').open()))
            require({r['prefix']+k for r in trials for k in 'bp'}==timed,'short trials')
        for g in groups:
            if g!='bp':
                run('confirm/audit_direct.py',g,'--check')
            run('confirm/paired_summary_sc.py',g,'--check-only')
            if g in diagnostic:
                run('confirm/diag_level0_sc.py','--group',g,'--check-only')
        print('PRIVATE_ARCHIVES_OK',len(runs),'runs,',len(l2),'L2 sources,',len(timed),'timed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archives-sha256',required=True)
    check(root,p.parse_args().archives_sha256)
