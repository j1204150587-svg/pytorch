"""Reproducible PyTorch 2.10 overlay. Read the archived source, never edit the installation."""
import argparse
import difflib
from hashlib import sha256
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SRC="09040d6d94e3739ffef30763c009db80c18ae10e5340cdb1347623d0e2c28c71"

def build(raw):
    if sha256(raw).hexdigest()!=SRC:
        raise ValueError("wrong source")
    text=old=raw.decode()
    def sub(needle,value):
        nonlocal text
        if text.count(needle)!=1:
            raise ValueError(needle)
        text=text.replace(needle,value)
    mark="if _retire and (not _scratch or _epoch):"
    sub(mark,'''_private_only = _ckpt_os.getenv("TORCH_NPU_CKPT_PRIVATE", "0") == "1"
if _private_only and (_scratch or _epoch or _retire or _int_enabled or _reuse_ready or _int_demand):
    raise ValueError("Private factory scheduling cannot be mixed with another forward policy")
if _private_only:
    _int_enabled = _int_demand = True
'''+mark)
    mark="        if _scratch:\n            opaque_call = "
    sub(mark,'''        if _private_only:
            # Ordinary arithmetic and all writes to origin-owned storage stay
            # on origin. Only fresh nonaliasing factories and subsequent writes
            # to an already guarded private allocation can enter this lane.
            move = (move and len(keys) == len(read)
                    and torch.Tag.dynamic_output_shape not in func.tags
                    and torch.Tag.data_dependent_output not in func.tags
                    and ((not mutable and alias is None and self._allocation(schema))
                         or (mutable and self._scratch_inplace(schema)
                             and len(keys) == len(set(keys)))))
'''+mark)
    sub("                elif (_retire and state is not None and state.branch is not None",
        "                elif ((_private_only or _retire) and state is not None and state.branch is not None")
    compile(text,"checkpoint_scratch.py","exec")
    delta=difflib.unified_diff(old.splitlines(True),text.splitlines(True),
                               "a/torch/utils/checkpoint.py","b/torch/utils/checkpoint.py")
    return {"private.patch":"".join(delta).encode(),"overlay/checkpoint_scratch.py":text.encode()}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path,nargs="?",default=ROOT.parent/"Qwen3-MoE-Infra67-retire/overlay/checkpoint_scratch.py")
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    for name,data in build(args.src.read_bytes()).items():
        path=ROOT/name
        if args.check:
            if path.read_bytes()!=data:
                raise ValueError(name)
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        print(sha256(data).hexdigest(),name)
