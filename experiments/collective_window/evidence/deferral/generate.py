"""Create a file overlay from PyTorch 2.10 and the frozen control launcher.
python3 -B deferral/generate.py refs/torch
"""
import difflib
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(path,digest):
    s=path.read_text(encoding="utf8")
    if hashlib.sha256(s.encode()).hexdigest()!=digest:
        raise ValueError(path)
    return s


def emit(path,content):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(content.encode("utf8"))


def once(s,a,b):
    if s.count(a)!=1:
        raise ValueError(a)
    return s.replace(a,b)


def overlay(root,out):
    patch=[]
    for name,digest in (
        ("autograd/profiler.py","b44b1e13f8ff8fb89df6ff5388e544738bca007f725f895d095a61778a6dfe10"),
        ("distributed/distributed_c10d.py","31155344233ae77360a630bbeacf1b43cfa18f1923cf2103cd5b3142db39ec5c")
    ):
        raw=source(root/name,digest)
        s=once(raw,"\nimport torch\n","\nimport torch\nimport _npu_collective_window as _npu_window\n")
        if name.startswith("autograd"):
            s=once(s,"            self.name, self.args\n        )\n        return self",
                     "            self.name, self.args\n        )\n        if not torch.jit.is_scripting():\n            _npu_window.enter()\n        return self")
            s=once(s,"        if not self.run_callbacks_on_exit:\n            return",
                     "        if not torch.jit.is_scripting():\n            _npu_window.leave(exc_type, exc_value, traceback)\n        if not self.run_callbacks_on_exit:\n            return")
        else:
            for fn in ("all_gather_into_tensor","reduce_scatter_tensor"):
                old="@_exception_logger\ndef "+fn+"("
                s=once(s,old,"@_exception_logger\n@_npu_window.collective\ndef "+fn+"(")
        compile(s,name,"exec")
        emit(out/name,s)
        patch.extend(difflib.unified_diff(raw.splitlines(True),s.splitlines(True),"a/torch/"+name,"b/torch/"+name))
    emit(out/"change.patch","".join(patch))


def main():
    out=Path(__file__).resolve().parent
    base=out.parent
    overlay(Path(sys.argv[1]),out)
    if len(sys.argv)>2 and sys.argv[2]=="--overlay-only":
        return
    lib=base/"sequence_pkg/torch_npu/lib/libtorch_npu.so"
    h=sha(lib)
    assert h==json.loads((base/"native/build.json").read_bytes())["new"]
    control=source(base/"variant-dmb.sh","84cb36be9e9be46a44f73e867971a2a91b63ce2bbe16a611af2da58caceb6fee")
    control=control.replace("addr_pkg","sequence_pkg").replace(
        "d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75",h)
    control=control.replace("$PWD/overlay:$PYTHONPATH","$PWD/deferral:$PWD/overlay:$PYTHONPATH")
    control+="""
export TORCH_NPU_COLLECTIVE_WINDOW=WINDOW_SWITCH TORCH_NPU_WINDOW_AUDIT=0
if [[ "$mode" = audit ]];then export TORCH_NPU_WINDOW_AUDIT=1; fi
echo "WINDOW $TORCH_NPU_COLLECTIVE_WINDOW AUDIT $TORCH_NPU_WINDOW_AUDIT"
sha256sum -c window.sha256 || return 27
"""
    for tag,number in (("wb","0"),("wf","1")):
        emit(base/("variant-"+tag+".sh"),control.replace("WINDOW_SWITCH",number))
    observer=base/"obs/sitecustomize.py"
    text=observer.read_text()
    old='"overlay","sitecustomize.py"'
    new='"deferral" if os.getenv("TORCH_NPU_COLLECTIVE_WINDOW") is not None else "overlay","sitecustomize.py"'
    if new not in text:
        emit(observer,once(text,old,new))
    files=[lib,base/"variant-wf.sh",base/"variant-wb.sh",base/"overlay/checkpoint_demand.py",
           base/"overlay/sitecustomize.py",out/"autograd/profiler.py",out/"distributed/distributed_c10d.py",
           out/"_npu_collective_window.py",out/"sitecustomize.py",observer]
    emit(base/"window.sha256","".join(f"{sha(p)}  {p.relative_to(base).as_posix()}\n" for p in files))


if __name__=="__main__":
    main()
