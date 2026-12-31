"""Validate a pinned slot capture, compare every row, restore the review and per-leg tables.
python -I -B -X utf8 replay_slot.py --sha256 HEX [--check]
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
root=Path(__file__).resolve().parent
def digest(raw):return hashlib.sha256(raw).hexdigest()
def table(raw):
    result={}
    for line in raw.decode('utf8').splitlines():
        val,key=line.split("  ",1)
        assert re.fullmatch('[a-f0-9]{64}',val) and key not in result
        result[key]=val
    return result
def read(hexval):
    raw=(root/'results.tgz').read_bytes()
    assert digest(raw)==hexval
    files={}
    with tarfile.open(mode='r:gz',fileobj=io.BytesIO(raw)) as t:
        for item in t:
            n=item.name
            assert (not item.linkname and item.isreg() and item.size<20<<20 and not item.sparse
                    and re.fullmatch(r'(?:(?:probe|slot1)/)?[A-Za-z0-9_][A-Za-z0-9_.-]*',n) and n not in files)
            files[n]=t.extractfile(item).read()
            assert len(files[n])==item.size
    assert table(files['results.sha256'])=={n:digest(b) for n,b in files.items() if n!='results.sha256'}
    for file,pin in [('local.sha256','c59ade535a7bd97406e51a0f2cad9c91abe2da8ea61764547bc7cbbc48f73f99'),
                     ('pinned.sha256','22c638f4933fbd3f56072ddf3b88dc6c08164ea304aca9501d677de69cf9f903'),
                     ('frozen.sha256','9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420')]:
        assert digest(files[file])==pin
        if file!='frozen.sha256':
            for name,h in table(files[file]).items():assert digest(files[name])==h,name
        else:
            for name in table(files[file]):assert (name+': OK\n').encode() in files['slot1.log'],name
    for n in ('probe/review.py','probe/slot.py','probe/protocol.py'):
        assert (root/n).read_bytes()==files[n]
    assert files['setup.status']==files['start.status']==files['slot1.exit']==b'0\n'
    for n in ('slot1.before','slot1.after','final_check.log'):
        assert files[n].count(b'No process in device')==2 and b'DEVICE_BUSY' not in files[n]
    return files
def replay(files):
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for n,b in files.items():
            if n.startswith('slot1.') or n.startswith('slot1/'):
                p=folder/n
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(b)
        # Only load the two local scripts verified against the pre-run manifest.
        x=subprocess.run([sys.executable,'-I','-B','-X','utf8','-c',
            "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('review',run_name='__main__')",
            str(root/'probe'),'slot1'],cwd=folder,capture_output=True)
        if x.returncode:raise ValueError(x.stderr.decode('utf8','replace'))
        assert x.stdout.replace(b'\r\n',b'\n')==files['slot1.review.json']
        report=json.loads(x.stdout)
    return report
def main():
    args=argparse.ArgumentParser()
    args.add_argument('--sha256',required=True)
    args.add_argument('--check',action='store_true')
    a=args.parse_args()
    files=read(a.sha256)
    report=replay(files)
    data=io.StringIO(newline='')
    w=csv.DictWriter(data,fieldnames=report['blocks'][0],lineterminator='\n')
    w.writeheader()
    w.writerows(report['blocks'])
    output={'blocks.csv':data.getvalue().encode(),
        'decision.json':(json.dumps({k:v for k,v in report.items() if k not in ('blocks','workers')},indent=2,allow_nan=False)+'\n').encode(),
        'input.sha256':(a.sha256+'  results.tgz\n'+digest(files['results.sha256'])+'  results.sha256\n').encode()}
    for n,raw in output.items():
        if a.check:assert (root/n).read_bytes()==raw
        else:
            with (root/n).open('xb') as dst:dst.write(raw)
    ev=root/'evidence'
    if a.check:
        assert {p.relative_to(ev).as_posix():p.read_bytes() for p in ev.rglob('*') if p.is_file()}==files
    else:
        ev.mkdir()
        for n,b in files.items():
            p=ev/n
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(b)
    print('SLOT_VERIFIED',len(files),report['trials_per_rank'],report['eligible_for_native_prototype'])
if __name__=='__main__':
    assert __debug__
    main()
