"""Recheck the frozen clip observer. Only execute scripts inside the pinned, verified archive."""
from pathlib import Path
from hashlib import sha256
import csv
import io
import json
import sys
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from collections import Counter
import argparse

PINS = [(".", "6a12bb584a3f70e4db538939525a1c4bf44782f140268167947934eb5ef834e1",
     "9c9313bdaa8529526bdd662806ce143564ed18076b77e8e304e1195e39d1a69a")]
def h(data):
    return sha256(data).hexdigest()

def pull(root, target, corrected):
    path, tar, manifest=PINS[0]
    folder=root/path
    data=(folder/"records.tgz").read_bytes()
    index=(folder/"records.sha256").read_bytes()
    assert h(data)==tar and h(index)==manifest
    items=[s.split("  ",1) for s in index.decode().splitlines()]
    files={name:digest for digest,name in items}
    assert len(files)==len(items)
    files["records.sha256"]=manifest
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as bundle:
        for obj in bundle:
            name=obj.name
            assert obj.isfile() and all(p.isidentifier() or p.replace(".","").replace("-","").replace("_","").isalnum() for p in name.split("/"))
            content=bundle.extractfile(obj).read()
            assert h(content)==files.pop(name)
            dest=target/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open("xb") as f:
                f.write(content)
            if (folder/name).is_file():
                assert (folder/name).read_bytes()==content,name
    assert not files
    assert (target/"collect.status").read_text().strip()==("0" if corrected else "1")
    log=(target/"final.log").read_text()
    assert log.count("No process in device")==2 and "DEVICE_BUSY" not in log
    print("RECORDS_OK",path,len(items))

def verify(root,keep):
    out=[]
    for corrected in [1]:
        with TemporaryDirectory() as tmp:
            base=Path(tmp)/"work"
            pull(root,base,corrected)
            for name in (["obs1","obs2"] if corrected else ["obs1"]):
                assert (base/(name+".exit")).read_text().strip()=="0"
                for rank in (0,1):
                    data=json.loads((base/name/f"rank00{rank}"/"update.json").read_bytes())
                    assert len(data["records"])==52 and data["completed"] and data["skipped"]==0
                    errors=Counter(z["error"] for z in data["errors"])
                    assert errors==({} if corrected else {"TypeError":20})
                    copies=[r for r in data["records"] if r["line"]==3508]
                    if corrected:
                        assert len(copies)==5
                        assert all(r["buf"]["same_impl"] is True and r["synced"]["same_impl"] is False for r in copies)
                    out.append(dict(revision=1,run=name,device=6+rank,records=len(data["records"]),
                                    type_errors=errors["TypeError"],skipped=data["skipped"],
                                    verified_different_impl=len(copies) if corrected else "",accepted=corrected))
                if corrected:
                    subprocess.run([sys.executable,"-I","-B","-X","utf8","check.py",name,"--check"],cwd=base,check=True)
                    for key in ("update_steps.csv","clip.csv","views.csv"):
                        if keep:
                            folder=root/name
                            folder.mkdir(exist_ok=True)
                            if not (folder/key).exists():
                                with (folder/key).open("xb") as f:
                                    f.write((base/name/key).read_bytes())
                        assert (base/name/key).read_bytes()==(root/name/key).read_bytes()
            if corrected:
                subprocess.run([sys.executable,"-I","-B","-X","utf8","-c",
                        "import runpy,sys;sys.path.insert(0,'.');sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",
                        "verify_update.py","obs1","obs2"],cwd=base,check=True)
            if keep:
                dst=root/PINS[0][0]/"evidence"
                assert not dst.exists()
                import shutil
                shutil.copytree(base,dst)
    outbuf=io.StringIO(newline="")
    w=csv.DictWriter(outbuf,fieldnames=list(out[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(out)
    table=root/"checks.csv"
    if keep:
        if not table.exists():
            with table.open("xb") as f:
                f.write(outbuf.getvalue().encode())
        assert table.read_bytes()==outbuf.getvalue().encode()
    else:
        assert table.read_bytes()==outbuf.getvalue().encode()
    print("CLIP_ARCHIVES_OK",len(out))

if __name__=="__main__":
    if not __debug__:
        raise ValueError("Python assertions are required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep",action="store_true",help="extract to fresh evidence directories")
    verify(Path(__file__).resolve().parent,parser.parse_args().keep)
