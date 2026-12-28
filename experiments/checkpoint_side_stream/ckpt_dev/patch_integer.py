"""Apply only to the frozen checkpoint.py via the original D builder."""
from pathlib import Path
from patch_bounded import patch
import sys, hashlib
s = patch(Path(sys.argv[1]).read_bytes()).decode()
def edit(x,y):
    global s
    assert s.count(x)==1,x
    s=s.replace(x,y)
where="def _npu_ckpt_inputs(fn, inputs):"
edit(where,Path(__file__).with_name("integer.inc").read_text(encoding="utf8")+"\n\n"+where)
edit('if _npu_ckpt_enable and device_type == "npu":',
     'if (_npu_ckpt_enable or _int_enabled) and device_type == "npu":')
edit("        yield\n        if (versions is not None and frame.weak_holders",
     "        with _int_scope(module, origin, versions):\n            yield\n        if (_npu_ckpt_enable and versions is not None and frame.weak_holders")
compile(s,"torch/utils/checkpoint.py","exec")
p=Path(sys.argv[2])
p.write_bytes(s.encode())
print(hashlib.sha256(p.read_bytes()).hexdigest(),p)
