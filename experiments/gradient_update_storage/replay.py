"""Recheck both frozen observers. Only execute scripts inside the pinned, verified repair."""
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

PINS = [
    (".", "9175f9612c9667ec098cb6eba852d4a98135c79d503a7b7fd42af919b0499da6",
     "be11176cc5f903ef12d67322285f2712f9853cc7e77396f36f8ff6df6512322b"),
    ("fixed", "ed34a5006134fc128ad37e29cc2ad3005b1c45986259508779d30352ad8b5dc4",
     "a3e7e82785380d089f4c9a4d67e5e06639dabf0b80404fa67480d7c4bf6450ce")]
def h(data):
    return sha256(data).hexdigest()

def pull(root, target, corrected):
    path, tar, manifest=PINS[corrected]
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
    for corrected in [0,1]:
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
                    out.append(dict(revision=corrected+1,run=name,device=6+rank,records=len(data["records"]),
                                    type_errors=errors["TypeError"],skipped=data["skipped"],
                                    verified_different_impl=len(copies) if corrected else "",accepted=corrected))
                if corrected:
                    subprocess.run([sys.executable,"-I","-B","-X","utf8","check.py",name,"--check"],cwd=base,check=True)
                    if keep:
                        folder=root/"fixed"/name
                        folder.mkdir(exist_ok=True)
                        if not (folder/"update_steps.csv").exists():
                            with (folder/"update_steps.csv").open("xb") as f:
                                f.write((base/name/"update_steps.csv").read_bytes())
                    assert (base/name/"update_steps.csv").read_bytes()==(root/"fixed"/name/"update_steps.csv").read_bytes()
            if corrected:
                subprocess.run([sys.executable,"-I","-B","-X","utf8","-c",
                        "import runpy,sys;sys.path.insert(0,'.');sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",
                        "verify_update.py","obs1","obs2"],cwd=base,check=True)
            if keep:
                dst=root/PINS[corrected][0]/"evidence"
                assert not dst.exists()
                import shutil
                shutil.copytree(base,dst)
    outbuf=io.StringIO(newline="")
    w=csv.DictWriter(outbuf,fieldnames=list(out[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(out)
    table=root/"checks.csv"
    if keep:
        with table.open("xb") as f:
            f.write(outbuf.getvalue().encode())
    else:
        assert table.read_bytes()==outbuf.getvalue().encode()
    print("UPDATE_ARCHIVES_OK",len(out))

if __name__=="__main__":
    if not __debug__:
        raise ValueError("Python assertions are required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep",action="store_true",help="extract to fresh evidence directories")
    verify(Path(__file__).resolve().parent,parser.parse_args().keep)
