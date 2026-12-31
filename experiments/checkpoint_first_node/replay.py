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
        require(not report['incomplete'],'partial pack')
        pack=json.loads((out/'pack_report.json').read_bytes())
        runs=pack['runs']
        require(all(x['status']=='0' and not x['missing'] for x in runs.values()),'incomplete run')
        base={'gb','gn','vb1','vn','vb2','db','dn','d2n','d2b'}
        timed=set(runs)-base
        require(base<=runs.keys() and all(re.fullmatch('[stu][12][bn]',x) for x in timed),'unexpected legs')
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
        for k in ('b','n'):
            raw=(out/f'g{k}.log').read_bytes()
            require(all(raw.count(f'NODE_GUARD_OK rank={r} arm={k}'.encode())==1 for r in (0,1)),k)
        for path,pin in [('scratch.sha256','2b0a452f5cf218d3b33c7d28b08418a704c9896b4698c27d804d132fb8c720de'),
                         ('protocol.sha256','c71e1bdc846e838b232d74497d53608ce751ca36eb6f3ea1fe3ad24c78ebfd8f'),
                         ('local.sha256','1fbb48fbbc71eabadbcee9331591e4c7c30fe50b2c568af0be894d39648ea988'),
                         ('frozen.sha256','9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420'),
                         ('rescreen/input.sha256',h(root/'rescreen/input.sha256'))]:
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
                "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",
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
            require(old==(root/k).read_bytes(),k)
        if timed:
            require(json.loads((out/'refs/node_check.json').read_bytes())['structural_pass'],'unexpected timing')
            before=h(out/'short_node.csv')
            run('validate.py','short')
            require(h(out/'short_node.csv')==before,'timing mismatch')
            run('rescreen/clean.py','--check')
            trials=list(csv.DictReader((out/'rescreen/attempts.csv').open()))
            require({r['prefix']+k for r in trials for k in 'bn'}==timed,'short trials')
        print('NODE_ARCHIVES_OK',len(runs),'runs,',len(l2),'L2 sources,',len(timed),'timed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archives-sha256',required=True)
    check(root,p.parse_args().archives_sha256)
