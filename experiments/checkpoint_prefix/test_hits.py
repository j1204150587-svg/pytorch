"""Synthetic counter tests only. No device data and no performance claims."""
from contextlib import redirect_stdout
from pathlib import Path
import json
import io
import sys
import types
from unittest.mock import patch

def check(condition, message):
    if not condition:
        raise AssertionError(message)

with patch.dict(sys.modules, {"compare": types.SimpleNamespace(ARMS={},NAMES={}),
                              "verify": types.SimpleNamespace(check=check)}):
    from validate import hits

def rows(arm, case, edit=None):
    n=140
    normal=2**n-1
    later=normal-(2**28-1)
    a=112 if case=="fallback" else 140
    b=140 if case=="full" else 112
    prefix=dict(mark=a,armed=a,wait=a,join=a,factory=a+b,input=a+b,write=b)
    prefix.update({"op_aten.ones_like.default":a,"op_aten.new_zeros.default":b,
                   "op_aten.scatter_add_.default":b})
    data=dict(enabled=True,file="/unit/overlay/checkpoint_scratch.py",bound_wait=130,bound_ready=9,
              bound_mark=n,replay=n,ready=n,joined=n,unpack_record=8400,input_record=700)
    if arm=="f":
        data.update({"integer_prefix_"+k:v for k,v in prefix.items()})
        data.update(integer_frames=n,integer_demand_activated=n,integer_visits=5000,
                    prefix_write_mask=normal if b==n else later,
                    prefix_factory1_mask=normal if a==n else later,
                    prefix_factory2_mask=normal if b==n else later)
    if edit:
        data.update(edit)
    log="NPU_STAGE_HIT device=1 bytes=3009491280 mod512=336 free=999999999 slot=1\n"*5
    for rank in ("0","1"):
        log+="NPU_CKPT_SIDE "+json.dumps(dict(data,rank=rank))+"\n"
    with redirect_stdout(io.StringIO()):
        return list(hits("v"+arm+"1",log))

for arm, case in (("b","off"),("f","fallback"),("f","partial"),("f","full")):
    out=rows(arm,case)
    check([o["first"] for o in out]==[case,case],out)
for arm, edit in (("f",{"prefix_write_mask":2**140-2}),
                  ("f",{"prefix_factory1_mask":2**112-1}),
                  ("f",{"integer_prefix_write":139}),
                  ("f",{"integer_prefix_unexpected":1}),
                  ("f",{"integer_prefix_capacity":1}),
                  ("f",{"integer_prefix_op_unknown":1}),
                  ("b",{"integer_prefix_factory":1}),
                  ("f",{"integer_calls":1}),
                  ("f",{"replay":139})):
    try:
        rows(arm,"full",edit)
    except AssertionError:
        pass
    else:
        raise AssertionError(edit)
print("PREFIX_HITS_TEST_OK",4,9)
