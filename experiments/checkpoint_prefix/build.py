"""Rebuild the opt-in PyTorch prefix overlay from the versioned PRIVATE implementation."""
import argparse
import difflib
from hashlib import sha256
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SRC="ee8d4c2cbfb9091e30d9a3e8e940ff47385378c8a41216bc9997dca2cbbe8c4d"

def build(raw):
    if sha256(raw).hexdigest()!=SRC:
        raise ValueError("wrong source")
    old=text=raw.decode()
    def sub(mark,value):
        nonlocal text
        if text.count(mark)!=1:
            raise ValueError(mark)
        text=text.replace(mark,value)

    mark="if _private_only and (_scratch or"
    sub(mark,'''_prefix_enabled = _ckpt_os.getenv("TORCH_NPU_CKPT_PREFIX", "0") == "1"
if _prefix_enabled and (_scratch or _epoch or _retire or _int_enabled or _reuse_ready or _int_demand):
    raise ValueError("Use the prefix policy alone or with private factories")
'''+mark)
    sub("if _private_only:\n    _int_enabled = ", "if _private_only or _prefix_enabled:\n    _int_enabled = ")
    mark="class _IntBranch(_IntMode):"
    sub(mark,(ROOT/"prefix.inc").read_text(encoding="utf8").rstrip()+"\n\n\n"+mark)
    mark='        _int_count("frames")\n\n    def join(self):'
    sub(mark,'''        self.window = _PrefixWindow(self) if _prefix_enabled else None
'''+mark+'''
        if self.window is not None:
            self.window.finish()''')
    mark="        if _private_only:\n            # Ordinary arithmetic"
    sub(mark,'''        if self.window is not None:
            taken, pending = self.window.before(func, args, kw, schema, read, keys, regular, alias)
            if taken:
                return pending
            if not _private_only:
                move = False
'''+mark)
    mark="            if (_scratch and regular and alias is None and not mutable and not opaque"
    sub(mark,'''            if self.window is not None:
                self.window.after(pending, out, func, schema, read, keys, regular, alias)
'''+mark)
    mark='            if not mutable and func.namespace == "aten":'
    sub(mark,'            if not mutable and func.namespace == "aten" and (not _prefix_enabled or _private_only):')
    mark='        for x, k in zip(read, keys):\n            if k not in self.private and k not in self.protected:'
    sub(mark,'''        if self.window is not None:
            self.window.finish()
'''+mark)
    mark='        if move and mutable:\n            writes = '
    sub(mark,'''        if move and not mutable and _private_only and len(self._allocations) >= 8:
            self.join()
            self.disabled = True
            _int_count("private_capacity")
            return func(*args, **kw)
'''+mark)
    compile(text,"checkpoint_scratch.py","exec")
    delta=difflib.unified_diff(old.splitlines(True),text.splitlines(True),
                               "a/torch/utils/checkpoint.py","b/torch/utils/checkpoint.py")
    return {"prefix.patch":"".join(delta).encode(),"overlay/checkpoint_scratch.py":text.encode()}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("src",type=Path,nargs="?",default=ROOT.parent/"Qwen3-MoE-Infra67-private/overlay/checkpoint_scratch.py")
    opt=p.add_mutually_exclusive_group()
    opt.add_argument("--check",action="store_true")
    opt.add_argument("--refresh-dev",action="store_true")
    args=p.parse_args()
    for name,data in build(args.src.read_bytes()).items():
        path=ROOT/name
        if args.check:
            if path.read_bytes()!=data:
                raise ValueError(name)
        else:
            if (ROOT/"local.sha256").exists():
                raise ValueError("already frozen")
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("wb" if args.refresh_dev else "xb") as f:
                f.write(data)
        print(sha256(data).hexdigest(),name)
