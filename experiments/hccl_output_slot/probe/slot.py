"""Two local NPU ranks under the existing guarded micro runner. No model imports."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from protocol import SETTINGS, SHIFT, blocks, check_info, code_hashes, geometry, require


def preflight():
    env = os.environ
    require(len(sys.argv)==2,"usage via guarded runner: probe/slot.py OUTPUT")
    rank = int(env["LOCAL_RANK"])
    require(rank in (0,1) and rank==int(env["RANK"]), "two local ranks required")
    require(all(env.get(k)==v for k,v in SETTINGS.items()), "unexpected runner environment")
    for k in ("TORCH_NPU_HCCL_STAGE_INPUT","TORCH_NPU_HCCL_STAGE_OUTPUT",
              "TORCH_HCCL_ZERO_COPY","TORCH_NPU_CKPT_SIDE_STREAM"):
        require(env.get(k,"0")=="0", "unexpected overlay",k)
    require(not env.get("HCCL_BUFFSIZE") and not env.get("PYTORCH_NPU_ALLOC_CONF"),"nondefault policy")
    return rank,Path(sys.argv[1])


def barrier():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def check_all(x,ref,what):
    require(x.shape==ref.shape and x.dtype==ref.dtype,"wrong shape/dtype",what)
    for i in range(0,x.numel(),1<<27):
        require(torch.equal(x[i:i+(1<<27)],ref[i:i+(1<<27)]),"data mismatch",what,i)


def identity(t):
    return (t.untyped_storage()._cdata,t.data_ptr(),t.storage_offset(),
            tuple(t.shape),tuple(t.stride()),t.dtype,t.device,t.requires_grad)


def fixtures(size):
    n = size//2
    kw = dict(device=f"npu:{rank}",dtype=torch.bfloat16)
    base = torch.empty(2*n,**kw)
    ref = torch.empty_like(base)
    # Distinct rank data and block boundaries, all exactly representable in BF16.
    rng = torch.Generator().manual_seed(1234)
    for owner,part in enumerate(ref.split(n)):
        pattern = torch.randint(-90,91,(1<<21,),generator=rng,dtype=torch.int8)
        pattern = pattern.to(dtype=kw["dtype"]).to(kw["device"])
        for block,x in enumerate(part.split(pattern.numel())):
            x.copy_(pattern[:x.numel()])
            x[:4].fill_(100+owner*40+block%37)
            x[-4:].fill_(-100-owner*40-block%37)
        for j,k in enumerate((1,2,32,52428799,52428800,n//2,n-2,n-1)):
            part[k:k+1].fill_(180+owner*10+j)
    src = base.narrow(0,rank*n,n)
    peer = base.narrow(0,(1-rank)*n,n)
    require(base.data_ptr()%512==0 and base.storage_offset()==0 and src.storage_offset()==rank*n
            and base.untyped_storage()._cdata==src.untyped_storage()._cdata
            and base.data_ptr()+size*rank==src.data_ptr() and src.nbytes==size
            and base.nbytes==2*size and size%128==80 and size>=1<<30
            and base.is_contiguous() and src.is_contiguous(),"not an exact local slot")
    return base,src,peer,ref,kw


def submit(base,src,peer,kw,plan):
    n = src.numel()
    recv = base
    if plan["staged"]:
        pad = SHIFT//base.element_size()
        recv = torch.empty(2*n+pad,**kw).narrow(0,pad,2*n)
    send = src
    if rank==1:
        send = recv.narrow(0,n,n) if plan["merged"] else torch.empty_like(src)
        send.copy_(src,non_blocking=True)
    # The sole legal overlap here is the exact local receive slot. Validate
    # before HCCL, including asymmetric fallback. Never retry after submission.
    alias = send.untyped_storage()._cdata==recv.untyped_storage()._cdata
    require(int(alias)==plan["send_alias"] and (not alias or
            send.data_ptr()==recv.data_ptr()+rank*src.nbytes),"wrong local slot")
    require(send.data_ptr()%512==plan["send512"] and recv.data_ptr()%512==plan["recv512"],
            "bad offsets")
    work = dist.all_gather_into_tensor(recv,send,async_op=False)
    require(work is None,"unexpected Work")
    if plan["staged"]:
        peer.copy_(recv.narrow(0,(1-rank)*n,n),non_blocking=True)
    return recv,send


def run(writer):
    current = None
    trial = 0
    for group,size,order,arm,warm,samples in blocks():
        if size!=current:
            if current is not None:
                del base,src,peer,ref,kw
                barrier()
                torch.npu.empty_cache()
            base,src,peer,ref,kw = fixtures(size)
            current = size
        plan = geometry(rank,size,arm)
        aliases = (base,src,peer)
        baseline = [identity(x) for x in aliases]
        for step in range(-warm,samples):
            # Vary both payloads each trial. Poison the caller's remote slot.
            trial += 1
            for owner,c in enumerate(ref.split(src.numel())):
                c[:1].fill_(210+owner*15+step)
                c[3:4].fill_(trial*(1 if owner else -1))
            src.copy_(ref.narrow(0,rank*src.numel(),src.numel()))
            peer.fill_(-233)
            versions = [x._version for x in aliases]
            barrier()
            torch.npu.reset_peak_memory_stats()
            start_bytes = torch.npu.memory_allocated()
            t0 = time.perf_counter_ns()
            recv,send = submit(base,src,peer,kw,plan)
            torch.npu.synchronize()
            elapsed = time.perf_counter_ns()-t0
            peak = torch.npu.max_memory_allocated()
            barrier()
            require(baseline==[identity(x) for x in aliases],"caller metadata changed")
            delta = [x._version-v for x,v in zip(aliases,versions)]
            # This is a Python transport probe. Its explicit copy_ bumps the
            # caller version, unlike the internal c10d post hook in native J.
            require(delta==[plan["staged"]]*3,"unexpected caller version delta",delta)
            check_all(base,ref,"original output")
            if recv is not base:
                check_all(recv,ref,"temporary output")
            check_all(send,ref.narrow(0,rank*src.numel(),src.numel()),"HCCL input")
            row = dict(rank=rank,group=group,bytes=size,order=order,arm=arm,step=step,
                warmup=int(step<0),ns=elapsed,**plan,version_delta=delta[0],
                allocated=start_bytes,peak=peak,peak_delta=peak-start_bytes,verified=1)
            if writer.fieldnames is None:
                writer.fieldnames = list(row)
                writer.writeheader()
            writer.writerow(row)
            del recv,send
        print("CHECKED",rank,group,size,order,arm,warm,samples,flush=True)
        del aliases


def main():
    global torch,dist,rank
    rank,dst = preflight()
    import torch
    import torch_npu
    import torch.distributed as dist
    require(torch.npu.device_count()==2,"expected exactly two visible NPUs")
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl")
    torch.manual_seed(1234)
    libs = {x.split()[-1] for x in Path("/proc/self/maps").read_text().splitlines()
            if x.endswith("/libtorch_npu.so")}
    require(len(libs)==1,"loaded libraries",libs)
    lib, = libs
    with open(lib,"rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    info = dict(rank=rank,device=f"npu:{rank}",devices=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        host=os.environ["HCCL_OP_EXPANSION_MODE"],pid=os.getpid(),cpus=sorted(os.sched_getaffinity(0)),
        torch=str(torch.__version__),pta=str(torch_npu.__version__),lib=lib,sha=sha,
        settings={k:os.environ[k] for k in SETTINGS},sources=code_hashes())
    check_info(info,rank)
    dst.mkdir(exist_ok=True)
    with (dst/f"info{rank}.json").open("x") as fp:
        json.dump(info,fp,sort_keys=True)
    with (dst/f"time{rank}.csv").open("x",newline="",buffering=1) as fp, torch.no_grad():
        run(csv.DictWriter(fp,fieldnames=None,lineterminator="\n"))
    barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    main()
