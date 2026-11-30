"""Compare the staged native scalar-div entry against its unchanged out= fallback on the 910."""
import ctypes
import json
import os
from pathlib import Path
import sys

schedule=Path(sys.argv[1])
dest=Path(sys.argv[2])
decision=json.loads(Path(sys.argv[3]).read_bytes())
arm=sys.argv[4]
os.environ["NPU_HSTU_SIDE_DIV"]="off" if arm=="A" else decision["selected"]
os.environ["NPU_HSTU_SIDE_DIV_AUDIT"]="1"
from div_probe import inputs,raw_words,word_differences
import torch
import torch_npu
torch.npu.set_device(0)
library=Path(torch_npu.__file__).parent/"lib/libtorch_npu.so"
counter=ctypes.CDLL(str(library)).npu_hstu_side_div_count
counter.argtypes=(ctypes.c_uint,)
counter.restype=ctypes.c_uint64
def counts():return [counter(i) for i in range(3)]
def ref(x,v):
    y=torch.empty_like(x,memory_format=torch.contiguous_format)
    return torch.ops.aten.div.out(x,torch.tensor(v),out=y)
rng=torch.Generator().manual_seed(1234)
rows=[]
def check(x,v,tag,eligible=True):
    original=raw_words(x).clone()
    expected=ref(x,v)
    begin=counts()
    y=torch.ops.aten.div.Scalar(x,v)
    after=counts()
    y2=torch.ops.aten.div.Scalar(x,v)
    diff,classes,detail,examples=word_differences(raw_words(expected),raw_words(y))
    assert diff==classes["nan_encoding_only"],(tag,classes,examples)
    assert y.dtype==expected.dtype and y.stride()==expected.stride() and y.is_contiguous()
    assert len({a.untyped_storage().data_ptr() for a in (x,y,y2,expected)})==4
    before=raw_words(y2)
    y.zero_()
    assert torch.equal(raw_words(x),original) and torch.equal(raw_words(y2),before)
    assert after[0]-begin[0]==int(eligible and arm=="B"),(tag,begin,after)
    rows.append(dict(case=tag,shape=list(x.shape),offset=x.storage_offset(),diff=diff,
                     classes=classes,detail=detail,examples=examples,eligible=after[0]-begin[0]))
schedule=json.loads(schedule.read_bytes())
for i,(b,l) in enumerate(schedule):
    w=torch.randint(-32768,32768,(b*l*64,),dtype=torch.int16,generator=rng)
    check(inputs(b,l,0 if i%2==0 else 7,w),4,"schedule-"+str(i))
stream=torch.npu.Stream()
with torch.npu.stream(stream):
    for p in range(8):
        check(inputs(4,32,7,torch.arange(8192*p,8192*(p+1),dtype=torch.int32).short()),4,"all-bf16-"+str(p))
    b,l=schedule[4]
    base=torch.randn(b,l,1,64,generator=rng).bfloat16().npu()
    x=base.detach().clone().requires_grad_()
    other=base.detach().clone().requires_grad_()
    shape=(b,l,4,64)
    upstream=torch.randn(*shape,generator=rng).bfloat16().npu()
    (x.expand(shape)/4).backward(upstream)
    (other.expand(shape).contiguous()/4).backward(upstream)
    assert torch.equal(raw_words(x.grad),raw_words(other.grad))
    check(base.expand(shape),3,"divisor-3",False)
    check(base.expand(shape).contiguous(),4,"dense",False)
torch.npu.synchronize()
dest.write_text(json.dumps(dict(arm=arm,library=str(library),checks=rows,counters=counts(),
                               grad_equal=True,streams=2,passed=True),indent=2)+"\n")
