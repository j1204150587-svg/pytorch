import os, json, sys, time, hashlib
from pathlib import Path
import torch, torch_npu
import torch.distributed as d
R=int(os.environ["LOCAL_RANK"])
torch.npu.set_device(R)
d.init_process_group('hccl')
p=Path(sys.argv[1])
p.mkdir(exist_ok=True)
lib,={l.split()[-1] for l in Path('/proc/self/maps').read_text().splitlines() if '/libtorch_npu.so' in l}
with open(lib,'rb') as f:
    elf = hashlib.file_digest(f,'sha256').hexdigest()
print('loaded',lib,elf,flush=True)
if os.environ.get('EXPECTED_ELF'):
    assert elf == os.environ['EXPECTED_ELF']
default=torch.npu.default_stream()
aux=torch.npu.Stream()
kw=dict(dtype=torch.bfloat16,device=f'npu:{R}')
N=1504745640
n=2**28+168
def check(x,v):
    for k in range(0,x.numel(),2**26):
        b=x[k:k+2**26]
        assert torch.equal(b,torch.full_like(b,v)),(v,k)
def gather(sz,nonblocking,stream,tag,offset=0,repeat=1):
    with torch.npu.stream(stream), torch.set_grad_enabled(tag!='frozen_grad'):
        out=torch.empty(2*sz,**kw)
        independent=offset is not None and offset>0
        x=torch.empty(sz+offset,**kw)[offset:] if independent else out[R*sz:(R+1)*sz]
        if tag=='frozen_grad':
            out.requires_grad_()
            x=out[R*sz:(R+1)*sz]
            assert x.requires_grad and out.requires_grad and not torch.is_grad_enabled()
        x.fill_(R+1)
        stream.synchronize()
        series=[]
        for i in range(repeat):
            t=time.perf_counter_ns()
            w=d.all_gather_into_tensor(out,x,async_op=nonblocking)
            if nonblocking:w.wait()
            stream.synchronize()
            series.append(time.perf_counter_ns()-t)
        for j in range(2):check(out[j*sz:(j+1)*sz],j+1)
        check(x,R+1)
        if tag=='frozen_grad':assert x.grad is None and out.grad is None and out.requires_grad and x.requires_grad
        stream.synchronize()
        return dict(case=tag,rank=R,sz=sz,mod=x.data_ptr()%512,outmod=out.data_ptr()%512,ns=series,peak=torch.npu.max_memory_allocated())
def exchange():
    sz=2**28
    x=torch.empty(sz+168,**kw)[168:]
    out=torch.empty_like(x)
    for j,b in enumerate(x.chunk(2)):b.fill_(R*2+j)
    w=d.all_to_all_single(out,x,async_op=True)
    del x
    tmp=torch.empty(sz+168,**kw)
    tmp.fill_(9)
    w.wait()
    for j,b in enumerate(out.chunk(2)):check(b,2*j+R)
    torch.npu.synchronize()
    return dict(case='alltoall',rank=R,sz=sz)
with (p/f'smoke{R}.jsonl').open('x',buffering=1) as f:
    for args in [(2**28,False,default,'aligned'),(2**28+128,False,default,'partial_alignment'),(2**27+168,False,default,'below_limit'),(n,True,aux,'other_stream'),(1024+168,False,default,'small'),(n,True,default,'async'),(n,False,default,'frozen_grad'),(n,True,default,'independent',168),(N,False,default,'payload',0,7)]:
        res=gather(*args)
        print(json.dumps(res),file=f)
        print('PASS',R,res,flush=True)
    print(json.dumps(exchange()),file=f)
    print('PASS exchange',R,flush=True)
d.barrier()
torch.npu.synchronize()
d.destroy_process_group()
