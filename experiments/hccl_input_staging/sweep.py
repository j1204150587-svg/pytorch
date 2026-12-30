import os, time, sys, json, csv, hashlib
from pathlib import Path
import torch, torch_npu
import torch.distributed as d
R=int(os.environ['LOCAL_RANK'])
torch.npu.set_device(R)
d.init_process_group("hccl")
p=Path(sys.argv[1])
p.mkdir(exist_ok=True)
lib,={l.split()[-1] for l in Path('/proc/self/maps').read_text().splitlines() if '/libtorch_npu.so' in l}
with open(lib,'rb') as f:
    elf = hashlib.file_digest(f,'sha256').hexdigest()
print('loaded',lib,elf,flush=True)
if os.environ.get('EXPECTED_ELF'):
    assert elf == os.environ['EXPECTED_ELF']
sync=torch.npu.synchronize
M=1024*1024
kw=dict(device=f'npu:{R}',dtype=torch.bfloat16)
with (p/f'r{R}.csv').open('x',buffering=1,newline='') as f:
    out=csv.writer(f)
    out.writerow('rank api order mb off step ns'.split())
    cases=[(api,mb,off) for api in ['ag','a2a'] for mb in (64,96,128,192,256,512,1024) for off in (336,16,256)]
    flat=torch.empty(1024*M+512,**kw)
    other=torch.empty(1024*M//2+512,**kw)
    for order in (0,1):
        for api,mb,off in (cases if order==0 else cases[::-1]):
            n=(mb*M+off)//2
            assert n%2==0
            target=flat[:n*2] if api=='ag' else flat[:n]
            src=target[n*R:n*(R+1)] if api=='ag' else other[off*R//2:off*R//2+n]
            src.fill_(R+1)
            fun=d.all_gather_into_tensor if api=='ag' else d.all_to_all_single
            sync()
            for i in range(5):
                t=time.perf_counter_ns()
                fun(target,src)
                sync()
                if i>=2:out.writerow([R,api,order,mb,off,i,time.perf_counter_ns()-t])
            for j,chunk in enumerate(target.chunk(2)):
                assert torch.equal(chunk,torch.full_like(chunk,j+1))
            if off==256:print('checked',api,order,mb,R,flush=True)
d.barrier()
sync()
d.destroy_process_group()
