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
    user_stop = pin == '9dfcf0ce461d20670b3726809df0905d2152bda0ee891ff57592c39d0eb88804'
    require(__debug__ and h(root/'unpack_verified.py')=='d15f2c3e1f9bc19d47ea335f2f7b55f40610579be8bdaf06aa2e936b67a8c18d','unpacker pin')
    sys.path.insert(0,str(root))
    from unpack_verified import unpack
    with TemporaryDirectory() as td:
        out=Path(td)/'run'
        report=unpack(root,out,pin=pin)
        pack=json.loads((out/'pack_report.json').read_bytes())
        runs=pack['runs']
        require(not report['incomplete'] and all(x['status']=='0' and not x['missing'] for x in runs.values()), 'incomplete run')
        base={'gb','gf','vb1','vf','vb2','db','df','d2f','d2b'}
        timed={x for x in runs if re.fullmatch('[stu][12][bf]',x)}
        registered=set()
        audits=set()
        groups=[]
        diagnostics=set()
        planned=set()
        for group in ('bf','direct','solo','dp'):
            manifest=out/f'paired_{group}.json'
            if not manifest.is_file():continue
            require(group=='bf' or 'bf' in groups, 'missing incremental group')
            require(group not in ('solo','dp') or 'direct' in groups, 'missing all-off reference')
            groups.append(group)
            if group=='direct':audits.update(('va1','va2','vf2'))
            if group in ('solo','dp'):
                arm='o' if group=='solo' else 'd'
                audits.update('v'+arm+i for i in ('1','2'))
            for path in (manifest,out/f'diag_{group}_level0.json'):
                if not path.exists():continue
                meta=json.loads(path.read_bytes())
                if path!=manifest:diagnostics.add(group)
                require((meta if path==manifest else meta['binding'])['group']==group,group)
                for row in meta['attempts']:
                    require(row['status'] in ('accepted','excluded'),row['status'])
                    for name in row['names']:
                        require(name not in planned,name)
                        planned.add(name)
                        if row['status']=='accepted':require(name in runs,name)
                        if name in runs:registered.add(name)
        expected_runs=base|timed|audits|registered
        require(set(runs)==expected_runs,'unexpected legs',set(runs)^expected_runs)
        if groups:
            require(h(root/'confirm/input.sha256')==h(out/'confirm/input.sha256'),'formal pins')
            for name,digest in inventory(out/'confirm/input.sha256').items():
                require(h(out/name)==h(root/name)==digest,name)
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
        for k in ('b','f'):
            raw=(out/f'g{k}.log').read_bytes()
            require(all(raw.count(f'PREFIX_GUARD_OK rank={r} arm={k}'.encode())==1 for r in (0,1)),k)
        for path,pin in [('scratch.sha256','014ff0ac72c12520665c317d990388a092157aabf5393c9734691ba326739b9d'),
                         ('protocol.sha256','f06f79e8dc459e3e9bda5deb2dc9e7f2ef81e8ac7363b03c2eb87a16c030631f'),
                         ('local.sha256','11944ac577147aaf3cebcfe6b3c856056e60ce0aad0688c892244d728b98fbcf'),
                         ('frozen.sha256','9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420'),
                         ('rescreen/input.sha256','9568dcab5b5d3576625eeeb81d1cddbb9a088cc603e533399a62e8d956b35c71')]:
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
        report=json.loads((root/'l2/replay/summary.json').read_bytes())
        require(report['structural_pass'] and report['frames']==672 and report['pair']=='bf'
                and not report['self_test'] and report['inputs']==24 and not report['issue_count']
                and h(root/'preview.tgz')==report['sources'][0]['archive_sha256']
                and h(root/'refs/traces.sha256')==report['sources'][0]['manifest_sha256'],'structure')
        require(bool(timed)==report['device_gate_pass'],'unexpected short timing')
        if timed:
            require(h(out/'refs/prefix_check.json')==h(root/'l2/replay/summary.json'),'device report')
            before=h(out/'short_prefix.csv')
            run('validate.py','short')
            require(h(out/'short_prefix.csv')==before,'timing mismatch')
            run('rescreen/clean.py','--check')
            trials=list(csv.DictReader((out/'rescreen/attempts.csv').open()))
            require({r['prefix']+k for r in trials for k in 'bf'}==timed,'short trials')
            short=list(csv.DictReader((out/'rescreen/selected.csv').open()))
            require(len(short)==2 and all(int(r['accepted'])==1 for r in short),'short selection')
            require(bool(groups)==all(float(r['gain_pct'])>0.2 for r in short),'formal gate')
        for group in groups:
            if user_stop:
                require(groups==['bf'] and not diagnostics and len(runs)==18,'stopped inventory')
                plan=json.loads((out/'paired_bf.json').read_bytes())
                require(list(plan['blocks'])==['steady_aa','steady_bb'] and len(plan['attempts'])==3,
                        'stopped controls')
                tail=plan['attempts'][-1]
                require(tail['status']=='excluded' and tail['reason']=='STOP' and tail['block']=='phase_aa'
                        and tail['names']==['nf_bf_1_1_a','nf_bf_1_2_a'] and tail['names'][0] in runs
                        and tail['names'][1] not in runs, 'stopped pair')
                require((out/'formal_bf.status').read_text().strip()=='1' and
                        (out/'formal_bf.out').read_text(encoding='utf8').rstrip().endswith('ValueError: STOP'),
                        'expected stop notice')
                run('confirm/paired_summary_sc.py','bf','--out','partial_checks')
                checks=out/'partial_checks'
                expected={f'paired_bf_{label}.csv' for label in ('legs','health','excluded')}
                require({f.name for f in checks.iterdir()}==expected,'no formal contrast permitted')
                for f in expected:
                    require((checks/f).read_bytes()==(root/'partial'/f).read_bytes(),'drift',f)
                with (checks/'paired_bf_legs.csv').open(encoding='utf-8-sig',newline='') as f:
                    rows=list(csv.DictReader(f))
                require([r['arm'] for r in rows]==list('aabb') and all(r['mode']=='steady'
                        and r['prefix']=='0' for r in rows),'control runs only')
                print('PREFIX_PARTIAL_EVIDENCE_ONLY',len(runs),'runs,',len(l2),'L2 files, 0 formal contrasts')
                return
            if group!='bf':run('confirm/audit_direct.py',group,'--check')
            run('confirm/paired_summary_sc.py',group,'--check-only')
            with (out/f'paired_{group}_summary.csv').open(encoding="utf-8-sig",newline="") as f:
                row,=csv.DictReader(f)
            require((group in diagnostics)==(row['verdict']=='input_confounded'),group,'diagnostic coverage')
            if group in diagnostics:run('confirm/diag_level0_sc.py','--group',group,'--check-only')
        print('PREFIX_ARCHIVES_OK',len(runs),'runs,',len(l2),'L2 sources,',len(timed),'timed')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archives-sha256',required=True)
    check(root,p.parse_args().archives_sha256)
