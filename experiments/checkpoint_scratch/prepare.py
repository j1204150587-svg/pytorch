"""Apply the scratch policy to an isolated, storage-protected checkpoint copy."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SOURCE = "ae1c4adb9ddb9fbab52660d99ff5b58f955d9a8d33043ee1319a0b1970e5bc64"
TARGET = "01e9ff777eea58792da870f71902aaa567e3c27dd42f1fd09697ef9ee2a69e48"

def read(path, checksum):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=checksum:
        raise ValueError("Unexpected source or generated file "+str(path))
    return data

def rebuild(path):
    src=read(path,SOURCE)
    patch=(HERE/'dev/scratch.patch').read_bytes().splitlines(keepends=True)
    assert patch[0].startswith(b'--- a/overlay/checkpoint_storage.py')
    assert patch[1].startswith(b'+++ b/overlay/checkpoint_scratch.py')
    patch[1]=b'+++ b/overlay/checkpoint_storage.py\n'
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'overlay/checkpoint_storage.py'
        p.parent.mkdir()
        p.write_bytes(src)
        subprocess.run(['git','-c','core.autocrlf=false','apply','--whitespace=error-all','-'],
                       cwd=tmp,input=b''.join(patch),check=True)
        data=read(p,TARGET)
    out=HERE/'overlay/checkpoint_scratch.py'
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        read(out,TARGET)
    else:
        with out.open('xb') as fp:
            fp.write(data)
    print(TARGET,out.name)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint_storage",type=Path)
    rebuild(ap.parse_args().checkpoint_storage)
