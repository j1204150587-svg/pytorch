"""CPU-only activation of each prefix policy under its actual environment flags."""
from pathlib import Path
import re
import sys
import types
from unittest.mock import patch

import torch

from paired_summary_sc import ARMS, CKPT, CHECKPOINT, sha


ROOT = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
STAGE = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"dev"))
from cpu import Device
from cases import clean, require, task


def run(label):
    folder = ROOT if label in "bf" else STAGE
    text = (folder/f"variant-sc{label}.sh").read_text(encoding="utf8")
    flags = dict(re.findall(r"\b(TORCH_NPU_(?:CKPT_\w+|HCCL_STAGE_INPUT))=([0-9]+)",text))
    side, stage, prefix = ARMS[label]
    require(flags["TORCH_NPU_HCCL_STAGE_INPUT"]==str(stage),label)
    # Match CPU guard convention. Collect in process, no atexit logging.
    flags["TORCH_NPU_CKPT_SIDE_AUDIT"]="0"
    c = types.ModuleType("checkpoint_cpu")
    c.__file__ = "in_memory_checkpoint.py"
    module = Device()
    source = (ROOT/CKPT).read_text(encoding="utf8")
    key = 'and device_type == "npu":'
    require(source.count(key)==1 and sha(ROOT/CKPT)==CHECKPOINT,"source")
    source = source.replace(key,'and device_type == "cpu":')
    with patch.dict("os.environ",flags):
        exec(compile(source,c.__file__,"exec"),c.__dict__)
    require(c._npu_ckpt_enable==c._npu_ckpt_bound==bool(side),label)
    require(not c._private_only and c._prefix_enabled==c._int_enabled==c._int_demand==bool(prefix),label)
    require(not (c._epoch or c._reuse_ready or c._retire or c._scratch or c._npu_ckpt_progress), label)
    c._infer_device_type = lambda *args: "cpu"
    c._get_device_module = lambda kind: module
    c._npu_ckpt_audit = True
    x = torch.arange(256,0,-1,dtype=torch.float32,requires_grad=True)
    ids = torch.arange(255,-1,-1,dtype=torch.int64)
    ref = x.detach().clone().requires_grad_(True)
    expected = task(ref,ids,"regular")
    expected.sum().backward()
    with patch.object(torch.Tensor,"record_stream",lambda x,st: module.trace.append(("protect",st.name))):
        val = c.checkpoint(lambda t: task(t,ids,"regular",c),x,use_reentrant=False)
        val.sum().backward()
    clean(c)
    torch.testing.assert_close(val,expected,rtol=0,atol=0)
    torch.testing.assert_close(x.grad,ref.grad,rtol=0,atol=0)
    expected_counts = dict(replay=side,joined=side,fallback_disabled=1-side,integer_calls=0,
                           integer_input=0,integer_join=0,integer_retired=0,integer_unexpected=0,
                           integer_scratch_write=0,integer_prefix_mark=prefix,integer_prefix_armed=prefix,
                           integer_prefix_wait=prefix,integer_prefix_join=prefix,integer_prefix_input=2*prefix,
                           integer_prefix_factory=2*prefix,integer_prefix_write=prefix,integer_prefix_unexpected=0)
    counts = {k:c._npu_ckpt_counts.get(k,0) for k in expected_counts}
    require(counts==expected_counts,(label,counts))
    print("CPU_POLICY_OK",label,counts)


if __name__=="__main__":
    torch.manual_seed(1234)
    for label in ARMS:
        run(label)
