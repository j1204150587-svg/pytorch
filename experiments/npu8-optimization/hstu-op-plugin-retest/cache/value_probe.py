"""Check Cat/Stack results and guard against stale addresses in an owner's isolated NPU process."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import torch_npu


def bytes_of(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def probe(out, device):
    torch.npu.set_device(device)
    main=torch.npu.current_stream()
    other=torch.npu.Stream(device=device)
    digest=hashlib.sha256()
    rows=[]
    # Main and other stream alternation, interleaved ops, independent current addresses and live older outputs.
    saved=[]
    live_inputs=[]
    for i in range(6):
        stream=main if i in (0,1,3,5) else other
        with torch.npu.stream(stream):
            n=(1052,1052,1052,1052,513,32)[i]
            generator=torch.Generator().manual_seed(220415+i)
            references=torch.randn(n*4+1,generator=generator,dtype=torch.float32)
            if i in (1,3):
                references[1:5]=torch.tensor([float("nan"),float("inf"),float("-inf"),-0.0])
            devices=references.to(device)
            # All inputs have a real, nonzero view offset in at least one test.
            spans=devices[1:].view(n,4)
            host_spans=references[1:].view(n,4)
            for op in ("stack","cat"):
                if op=="stack":
                    args=list(spans[:,0].unbind())
                    cpu=list(host_spans[:,0].unbind())
                else:
                    cat_dtype=torch.float32 if i==3 else torch.bfloat16
                    host_cat=host_spans.to(cat_dtype)
                    args=list(host_cat.to(device).unbind())
                    cpu=list(host_cat.unbind())
                if i in (0,1,2):
                    args=[t.clone() for t in args]
                    live_inputs.append(args)
                result=getattr(torch,op)(args,dim=0)
                expected=getattr(torch,op)(cpu,dim=0)
                stream.synchronize()
                got=result.cpu()
                if bytes_of(got)!=bytes_of(expected):
                    raise AssertionError(f"stale value or layout in {op} iteration {i}")
                digest.update(bytes_of(got))
                saved.append((result,expected))
                rows.append(dict(operator=op,iteration=i,stream="original" if stream==main else "second",
                                 n=n,dtype=str(got.dtype),elements=got.numel()))
    for result,expected in saved:
        if bytes_of(result.cpu())!=bytes_of(expected):
            raise AssertionError("older independent output changed")
    out.write_text(json.dumps(dict(cases=rows,sha256=digest.hexdigest(),passed=True),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="npu:0")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    probe(args.out,args.device)

