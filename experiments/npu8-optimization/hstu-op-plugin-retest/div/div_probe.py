"""Side-table scalar-div probes. Run on the frozen 910 environment under npu0.lock."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import os
os.environ["TORCH_NPU_QUEUE_NOTIFY_FULL_ONLY"]="0"
assert os.environ.get("ACLNN_CACHE_LIMIT") in (None,"")
assert (os.environ["TASK_QUEUE_ENABLE"],os.environ["NPU_DYNAMIC_REBASE_INDICES"],os.environ["NPU_DYNAMIC_REBASE_FORWARD"])==("1","1","1")
import torch
import torch_npu


def raw_words(x):
    return x.detach().cpu().contiguous().view(torch.int16)


def word_differences(stock,candidate):
    a=stock.int() & 0xffff
    b=candidate.int() & 0xffff
    bad=a!=b
    aa=a & 0x7fff
    bb=b & 0x7fff
    nan_a=aa>0x7f80
    nan_b=bb>0x7f80
    both_nan=nan_a & nan_b
    finite=(aa<0x7f80) & (bb<0x7f80)
    both_zero=(aa==0) & (bb==0)
    masks={
        "finite_value": bad & finite & ~both_zero,
        "signed_zero": bad & both_zero,
        "infinity": bad & ~nan_a & ~nan_b & ((aa==0x7f80) | (bb==0x7f80)),
        "nan_category": nan_a ^ nan_b,
        "nan_encoding_only": bad & both_nan,
    }
    counts={name:int(mask.sum().item()) for name,mask in masks.items()}
    different=int(bad.sum().item())
    assert sum(counts.values())==different
    details={
        "finite_involving_subnormal":int((masks["finite_value"] & (((aa>0)&(aa<0x80))|((bb>0)&(bb<0x80)))).sum().item()),
        "finite_zero_nonzero":int((masks["finite_value"] & ((aa==0) ^ (bb==0))).sum().item()),
        "nan_sign_changed":int((both_nan & ((a^b)&0x8000).ne(0)).sum().item()),
        "nan_payload_changed":int((both_nan & ((a^b)&0x7f).ne(0)).sum().item()),
    }
    examples={}
    for name,count in counts.items():
        if count:
            indices=torch.nonzero(masks[name],as_tuple=False)[:3].tolist()
            examples[name]=[dict(index=i,stock=int(a[tuple(i)]),candidate=int(b[tuple(i)])) for i in indices]
    return different,counts,details,examples


def ops(expanded, four, quarter):
    b,l,_,_ = expanded.shape
    compact = expanded.as_strided((b,l,1,64),(l*64,64,64,1),expanded.storage_offset())
    return {"scalar_div": lambda: torch.ops.aten.div.Scalar(expanded,4),
            "scalar_mul": lambda: torch.ops.aten.mul.Scalar(expanded,0.25),
            "compact_div": lambda: torch.ops.aten.div.Tensor(compact,four),
            "compact_mul": lambda: torch.ops.aten.mul.Tensor(compact,quarter)}


def inputs(b,l,offset,words):
    count=b*l*64
    backing=torch.empty(offset+count,dtype=torch.int16)
    backing[offset:]=words
    x=backing.view(torch.bfloat16).npu()[offset:].view(b,l,1,64)
    assert torch.equal(raw_words(x).reshape(-1),words)
    return x.expand(b,l,4,64)


def save(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("schedule",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    sched=json.loads(args.schedule.read_bytes())
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    four=torch.full((1,1,4,1),4,dtype=torch.bfloat16,device="npu")
    quarter=torch.full_like(four,0.25)
    torch.npu.synchronize()
    references=["scalar_mul","compact_div","compact_mul"]
    rng=torch.Generator().manual_seed(1234)
    special=[0,0x8000,1,0x8001,0x0080,0x8080,0x007f,0x807f,
             0x7f80,0xff80,0x7fa1,0xff81,0x7fc1,0x3f80,0xbf80]
    checks=[]
    def compare(x,label):
        variants=ops(x,four,quarter)
        original=raw_words(x).clone()
        a=variants["scalar_div"]()
        a_words=raw_words(a)
        for name in references:
            y=variants[name]()
            y2=variants[name]()
            words=raw_words(y)
            different,classes,details,examples=word_differences(a_words,words)
            distinct=len({t.untyped_storage().data_ptr() for t in (x,a,y,y2)})==4
            layout=(y.dtype==a.dtype and y.shape==a.shape and y.stride()==a.stride() and y.is_contiguous())
            y.zero_()
            alias=torch.equal(raw_words(x),original) and torch.equal(raw_words(y2),words)
            checks.append(dict(case=label,variant=name,shape=list(x.shape),offset=x.storage_offset(),
                               different_words=different,differences=classes,detail=details,examples=examples,
                               semantic_errors=different-classes["nan_encoding_only"],
                               distinct=distinct,layout=layout,mutation_independent=alias))
    for i,(b,l) in enumerate(sched):
        words=torch.randint(-32768,32768,(b*l*64,),dtype=torch.int16,generator=rng)
        words[:len(special)]=torch.tensor(special,dtype=torch.int32).short()
        compare(inputs(b,l,0 if i%2==0 else 7,words),"schedule-"+str(i))
    stream=torch.npu.Stream()
    with torch.npu.stream(stream):
        for page in range(8):
            words=torch.arange(page*8192,(page+1)*8192,dtype=torch.int32).short()
            compare(inputs(4,32,7,words),"all-bf16-"+str(page))
    torch.npu.synchronize()
    valid=[n for n in references if all(r["semantic_errors"]==0 and r["distinct"] and r["layout"]
                                        and r["mutation_independent"] for r in checks if r["variant"]==n)]
    bitwise=[n for n in valid if all(r["different_words"]==0 for r in checks if r["variant"]==n)]
    report=dict(schedule_sha256=hashlib.sha256(args.schedule.read_bytes()).hexdigest(),valid=valid,
                fully_bitwise_equal=bitwise,checks=checks)
    save(args.output/"semantics.json",report)
    # Profile every option, even a numerically rejected candidate, to distinguish mechanism from semantics.
    p=torch_npu.profiler
    cfg=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1)
    bank=[inputs(b,l,0,torch.randn(b*l*64,generator=rng).bfloat16().view(torch.int16)) for b,l in sched]
    xforms=[ops(x,four,quarter) for x in bank]
    for fun in (xforms[4],xforms[5]):
        for fn in fun.values():fn()
    torch.npu.synchronize()
    with p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],record_shapes=True,
                   experimental_config=cfg,on_trace_ready=p.tensorboard_trace_handler(str(args.output/"profile"))):
        for index in (4,5):
            for name,fn in xforms[index].items():
                with torch.profiler.record_function("D910_"+name+"_"+str(index)):
                    for _ in range(8): y=fn()
                    torch.npu.synchronize()
    # Require BF16 numeric semantics, zero signs and independent storage. Keep NaN encoding differences separate.
    timing=[]
    for name in valid:
        for order in ("AB","BA","AB","BA"):
            row=dict(variant=name,order=order)
            for arm in order:
                key="scalar_div" if arm=="A" else name
                for fn in xforms:fn[key]()
                torch.npu.synchronize()
                start=time.perf_counter()
                for _ in range(8):
                    for fn in xforms:y=fn[key]()
                torch.npu.synchronize()
                row[arm]=(time.perf_counter()-start)*1e6/(8*len(xforms))
            timing.append(row)
    save(args.output/"timing.json",dict(units="us per call",records=timing,
         median={n:{arm:median(r[arm] for r in timing if r["variant"]==n) for arm in "AB"} for n in valid}))


if __name__=="__main__":
    main()
