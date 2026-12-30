"""Build isolated checkpoint files from the exact installed PyTorch 2.10 source."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
BASE="b6ac0745d58fc891f0f741b433e4fdd59efb1e9fe991c6b3f2b8fc460f7d5d7a"
HARD="aa0f882bff285d6ad8e974a787972ff27ce37072816bac2296cb5395ad100c98"
END="7a8bbf37f0f51064cebdfb4b1006f849817016dc398b539e67b1b97ff4e3f13a"
def verify(f,h):
    data=f.read_bytes()
    if hashlib.sha256(data).hexdigest()!=h:
        raise ValueError("Unexpected source or patch output: "+str(f))
    return data
def apply(src,patch,dest):
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)/"torch/utils/checkpoint.py"
        p.parent.mkdir(parents=True)
        p.write_bytes(src)
        subprocess.run(["git","-c","core.autocrlf=false","apply","--whitespace=error-all",
                        HERE/"dev"/patch],check=True,cwd=folder)
        return verify(p,dest)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint_py",type=Path)
    args=parser.parse_args()
    src=verify(args.checkpoint_py,BASE)
    hard=apply(src,"torch210_to_hardened.patch",HARD)
    candidate=apply(src,"torch210_to_demand.patch",END)
    if apply(hard,"demand.patch",END)!=candidate:
        raise ValueError("Incremental patch mismatch")
    folder=HERE/"overlay"
    folder.mkdir(exist_ok=True)
    for name,data in (("hardened",hard),("demand",candidate)):
        path=folder/f"checkpoint_{name}.py"
        if path.exists():
            if path.read_bytes()!=data:raise FileExistsError(path)
        else:
            with path.open("xb") as f:f.write(data)
        print(hashlib.sha256(data).hexdigest(),path.name)
