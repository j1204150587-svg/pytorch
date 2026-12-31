"""Read allocator metadata before and after a collective. Do not touch its tensors."""
import os
import sys
import runpy
runpy.run_path('overlay/sitecustomize.py')
if os.path.basename(sys.argv[0]) == 'train.py' and 'LOCAL_RANK' in os.environ:
    try:
        import functools
        import json
        import time
        import traceback
        from pathlib import Path
        import torch
        import torch.distributed as dist

        rank = int(os.environ['LOCAL_RANK'])
        base = Path(sys.argv[sys.argv.index('--output-dir')+1])
        base.mkdir(exist_ok=True, parents=True)
        fp = (base / f'capacity{rank}.jsonl').open('x',buffering=1)
        def capture():
            clock = time.monotonic_ns()
            d = torch.npu.current_device()
            stream = torch.npu.current_stream()
            free, total = torch.npu.mem_get_info()
            segments = torch.npu.memory_snapshot()
            records = []
            for i,s in enumerate(segments):
                if s['device'] != d or s['segment_type']!='large':
                    continue
                blocks = [[j,b['size'],b['state']] for j,b in enumerate(s['blocks']) if b['size']>=1<<20]
                if not blocks:
                    continue
                records.append(dict(segment=i,same=s['stream']==stream.npu_stream,
                    expandable=s.get('is_expandable'),owner=s.get('segment_pool_id',s.get('owner_private_pool_id')),
                    total=s['total_size'],blocks=blocks))
            return dict(device=d,default=stream==torch.npu.default_stream(),free=free,total=total,
                allocated=torch.npu.memory_allocated(),reserved=torch.npu.memory_reserved(),
                keys=sorted(segments[0]),segments=records,time_ns=clock,cost_ns=time.monotonic_ns()-clock)
        def wrap(fn):
            @functools.wraps(fn)
            def record(output_tensor,input_tensor,*args,**kwargs):
                src,dst=input_tensor,output_tensor
                r=dict(rank=rank,name=fn.__name__,input_bytes=src.nbytes,output_bytes=dst.nbytes,
                       dtype=str(src.dtype),src_mod=src.data_ptr()%512,dst_mod=dst.data_ptr()%512,
                       alias=src.untyped_storage().data_ptr()==dst.untyped_storage().data_ptr(),
                       slot_delta=src.data_ptr()-dst.data_ptr(),before=capture())
                result=fn(output_tensor,input_tensor,*args,**kwargs)
                r['after']=capture()
                print(json.dumps(r,separators=(',',':')),file=fp)
                return result
            return record
        dist.all_gather_into_tensor=wrap(dist.all_gather_into_tensor)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(65)
