"""Verify checksums and process identity before running the recorded sibling analysis."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

root = Path(__file__).resolve().parent
def h(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def require(ok,why):
    if not ok:
        raise ValueError(why)

def unpack(dst,arc,index):
    bundle=root/"records.tgz"
    files=root/"records.sha256"
    require(h(bundle)==arc and h(files)==index,"outer checksum")
    rows = [x.split("  ",1) for x in files.read_text(encoding="utf8").splitlines()]
    digests={n:s for s,n in rows}
    require(len(rows)==len(digests) and "records.sha256" not in digests,"duplicate entry")
    digests["records.sha256"]=index
    total=0
    with tarfile.open(bundle,"r:gz") as tf:
        for entry in tf:
            name=entry.name
            total+=entry.size
            require(entry.isreg() and not entry.sparse and entry.size>=0 and total<=512<<20 and
                    all(x.replace("_","").replace(".","").replace("-","").isalnum() for x in name.split("/")),name)
            require(name in digests,name)
            dest=dst/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open("xb") as out, tf.extractfile(entry) as src:
                out.write(src.read())
            require(h(dest)==digests.pop(name),name)
            if (root/name).is_file():
                require(h(root/name)==h(dest),name)
    require(not digests,list(digests))
    print("Verified",len(rows),"files")
    for name in ("setup","collect"):
        require((dst/(name+".status")).read_text().strip()=="0",name)
    for name in ("obs1","obs2"):
        require((dst/(name+".exit")).read_text().strip()=="0",name)
    final=(dst/"final.log").read_text(encoding="utf8")
    require(final.count("No process in device")==2 and "DEVICE_BUSY" not in final,"final occupancy")
    for name in ("experiment.sha256","local.sha256","frozen.sha256"):
        for row in (dst/name).read_text(encoding="utf8").splitlines():
            sha,what=row.split("  ",1)
            require((what+": OK") in final,what)
            if (dst/what).is_file():
                require(h(dst/what)==sha,what)
    for name in ("sitecustomize.py","sibling_trace.py"):
        require(h(dst/"probe"/name)==h(root/"probe"/name),name)
    subprocess.run([sys.executable,"-I","-B","-X","utf8","-c",
        "import sys,runpy;sys.path.insert(0,'.');sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",
        "verify_sibling.py","obs1","obs2"],cwd=dst,check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",required=True)
    p.add_argument("--manifest",required=True)
    p.add_argument("--keep",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    require(__debug__,"use normal mode")
    with tempfile.TemporaryDirectory() as temp:
        dst=args.keep.resolve() if args.keep else Path(temp)/"run"
        dst.mkdir()
        unpack(dst,args.archive,args.manifest)
        subprocess.run([sys.executable,"-I","-B","-X","utf8",str(root/"probe/verify.py"),"obs1","obs2",
                        "--out",str(root/"analysis")]+(["--check"] if args.check else []),cwd=dst,check=True)
if __name__=="__main__":
    main()
