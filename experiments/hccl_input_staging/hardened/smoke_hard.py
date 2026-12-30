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
    del b  # Do not keep the last view alive after dropping the source.
    w=d.all_to_all_single(out,x,async_op=True)
    del x
    tmp=torch.empty(sz+168,**kw)
    tmp.fill_(9)
    w.wait()
    for j,b in enumerate(out.chunk(2)):check(b,2*j+R)
    torch.npu.synchronize()
    return dict(case='alltoall',rank=R,sz=sz)

def exchange_variable(tag, idx):
    # Unique input sizes let the existing audit line identify each call.
    q = 2**26
    matrix = [[q, 3*q + idx*512], [2*q, 2*q + idx*512 + 256]]
    send = matrix[R]
    recv = [row[R] for row in matrix]
    ns, nr = sum(send), sum(recv)
    assert ns >= 2**28 and nr % 256 == 0 and ns != nr
    shared = tag == 'shared_storage'
    offset = 128 if tag == 'output_offset' else 0
    cross = tag == 'cross_stream_wait'
    producer = aux if cross else default
    with torch.npu.stream(producer):
        if shared:
            # Same StorageImpl, disjoint byte ranges. No overlapping HCCL IO.
            backing = torch.empty(nr + 168 + ns, **kw)
            out = backing[:nr]
            x = backing[nr+168:]
            del backing
        else:
            x = torch.empty(ns + 168, **kw)[168:]
        for j, block in enumerate(x.split(send)):
            block.fill_(1 + 2*R + j)
        del block
        if tag == 'grad_enabled':
            x.requires_grad_()
            assert torch.is_grad_enabled()
    if cross:
        default.wait_stream(producer)
    if not shared:
        out = torch.empty(nr + offset, **kw)[offset:]
    srcmod, dstmod = x.data_ptr() % 512, out.data_ptr() % 512
    assert srcmod == 336 and dstmod == offset*2
    same = x.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
    assert same == shared
    assert torch.npu.current_stream() == default
    w = d.all_to_all_single(out, x, output_split_sizes=recv,
                            input_split_sizes=send, async_op=True)
    # Use a separate wait stream only for the cross-stream test. Issue another
    # matching-size allocation after dropping x, without assuming pointer reuse.
    del x
    with torch.npu.stream(producer):
        pressure = torch.empty(ns + 168, **kw)
        pressure.fill_(9)
        w.wait()
    if cross:
        default.wait_stream(producer)
    for j, block in enumerate(out.split(recv)):
        check(block, 1 + 2*j + R)
    torch.npu.synchronize()
    return dict(case=tag, rank=R, sz=ns, send=send, recv=recv, mod=srcmod,
                outmod=dstmod, same_storage=same, aux_wait=cross)

assert not sys.flags.optimize
assert d.get_world_size() == 2 and d.get_rank() == R
assert os.environ['TORCH_NPU_HCCL_STAGE_AUDIT'] == '1'
assert sys.argv[2:] in ([], ['--extra'])
if sys.argv[2:] == ['--extra']:
    cases = ['alltoallv', 'cross_stream_wait', 'shared_storage', 'output_offset', 'grad_enabled']
    with (p/f'smoke{R}.jsonl').open('x', buffering=1) as f:
        for idx, tag in enumerate(cases, start=1):
            res = exchange_variable(tag, idx)
            print(json.dumps(res), file=f)
            print('PASS', R, res, flush=True)
else:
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
