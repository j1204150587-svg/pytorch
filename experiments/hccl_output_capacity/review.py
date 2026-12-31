"""Verify both capacity diagnostics and summarize allocator choices, without NPU access."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import io
import json
import re
import tarfile

ROOT=Path(__file__).resolve().parent
ARCHIVE='4697f6f938fed1754bb83255095062b7255b1cb004de2c67b8d51f035ec9c813'
LIST='0ecf6c7fe1a3594aa2cfcf330fce3fb8780bbf2dddec1028ba8d686c86e4f50c'
PINS={'experiment.sha256':'414bde01d8d513c2a33d776d33f2b201baa2f84297f9712199e0c6cc6882999d',
      'frozen.sha256':'9f9d47b6784a7937dfbd0083553b79f9251b8a815fba8d0103ac73f7083f2420',
      'scratch.sha256':'19e6551bdc35cebb2f8452debcd5b2cf6acab9c1d73cf4c5813f8b02d70c5c79'}
B=3009491280
GiB=1<<30


def check(test,msg):
    if not test:
        raise ValueError(msg)


def h(data):
    return sha256(data).hexdigest()


def manifest(data):
    pairs=[r.split('  ',1) for r in data.decode().splitlines()]
    out={n:v for v,n in pairs}
    check(len(pairs)==len(out),'duplicate manifest entry')
    return out


def read():
    raw=(ROOT/'records.tgz').read_bytes()
    check(h(raw)==ARCHIVE,'archive changed')
    out={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for p in tf:
            check(p.name not in out and p.isfile() and p.size<10<<20,p.name)
            out[p.name]=tf.extractfile(p).read()
    listed=out.pop('records.sha256')
    check(h(listed)==LIST and (ROOT/'records.sha256').read_bytes()==listed,'manifest changed')
    hashes=manifest(listed)
    check(len(hashes)==54 and hashes=={n:h(b) for n,b in out.items()},'archive inventory')
    for file,pin in PINS.items():
        check(hashes[file]==pin,file)
        for n,v in manifest(out[file]).items():
            if n in out:
                check(h(out[n])==v,n)
            else:
                check((n+': OK').encode() in out['final.log'],n)
            if (ROOT/n).is_file():
                check(h((ROOT/n).read_bytes())==v,n)
    check(out['measure.status'].strip()==b'0' and out['watch.done'].strip(),'unfinished')
    return out


def boundary(data):
    lines=data.decode().splitlines()
    check(sum('No process in device' in s for s in lines)==2 and b'DEVICE_BUSY' not in data,'device busy')
    for rank in (0,1):
        check(['3',str(rank),str(rank+6),str(rank+6),'Ascend910'] in [s.split() for s in lines],'mapping')
    return lines[0]


def check_run(src,n,ref):
    check(src[n+'.exit'].strip()==b'0',n)
    start=boundary(src[n+'.before'])
    end=boundary(src[n+'.after'])
    check(start<end,n)
    log=src[n+'.devices'].decode()
    procs=re.findall(r'^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\S+)',log,re.M)
    parents={p for p,_,cmd in procs if cmd in ('pt_elastic','torchrun')}
    workers={p for p,parent,cmd in procs if parent in parents and cmd.startswith('python')}
    check(len(workers)==2 and workers==set(re.findall(r'Process id:\s*(\d+)',log))
          and 'sampling failed' not in log,'occupancy')
    obs=[r for r in csv.DictReader(io.StringIO(src['health.csv'].decode())) if r['run']==n and r['worker']]
    check({r['pid'] for r in obs}==workers and {r['worker'] for r in obs}=={'0','1'},'monitor')
    body=src[n+'.log'].decode(errors='replace')
    for tag in ('variant cap 00000 mode short','CAPACITY_OBSERVER=1 INPUT=1 STAGE_AUDIT=1',
                'POLICY default default 0 6,7','CHECKPOINT_SIDE 1 AUDIT 0 INTEGRAL 0',
                'SCRATCH_CONF 0','EPOCH_CONF 0','RETIRE_CONF 0','DEMAND 0','EVENT_REUSE 0 PROGRESS 0'):
        check(body.splitlines().count(tag)==1,tag)
    hits=re.findall(r'NPU_STAGE_HIT device=1 bytes=3009491280 mod512=336 free=(\d+) slot=1',body)
    check(len(hits)==14==body.count('NPU_STAGE_HIT') and min(map(int,hits))>=GiB//2,'staging')
    for i in (0,1):
        f=lambda k: json.loads(src[f'{n}/rank00{i}/{k}.json'])
        rt,m=f('runtime'),f('metrics')
        cfg=f('deepspeed'),f('moe_config'),rt['switches']
        check(ref.setdefault('cfg',cfg)==cfg and ref.setdefault(i,m['step_shapes'])==m['step_shapes'],'shape or cfg')
        check(rt['seed']==1234 and rt['rank']==i and rt['world_size']==2 and rt['checkpoint_layers']
              and rt['batch_size_per_rank']==1024 and rt['encoder_trainable_parameters']==2995716096
              and rt['num_experts']==32 and rt['top_k']==5 and rt['expert_parallel_size']==1
              and rt['torch']=='2.10.0+cpu' and rt['torch_npu']=='2.10.0.post6+git38e483e.hstu5.default1'
              and rt['deepspeed']=='0.19.3' and rt['warmup_steps']==4 and m['steps']==10
              and m['global_steps']==14 and not m['skipped_steps'] and not m['profiled']
              and len(m['step_shapes'])==10 and all(s['samples']==1024 for s in m['step_shapes']),n)
        check(list(rt['libtorch_npu'].values())==[manifest(src['scratch.sha256'])['addr_pkg/torch_npu/lib/libtorch_npu.so']],n)
        check(len(rt['switches'])==9 and all(v==str(int(k=='TASK_QUEUE_ENABLE')) for k,v in rt['switches'].items()),'flags')
    return start,end


def row(n,rank,step,r):
    check(r['rank']==rank and r['alias'] and r['input_bytes']==B and r['output_bytes']==2*B and
          r['slot_delta']==rank*B and r['src_mod']==rank*336 and r['dst_mod']==0 and
          r['dtype']=='torch.bfloat16' and r['name']=='all_gather_into_tensor','tensor')
    u,v=r['before'],r['after']
    check(all(x['device']==rank and x['default'] and x['cost_ns']>0 and
              'segment_pool_id' in x['keys'] for x in (u,v)) and u['time_ns']<v['time_ns'],'snapshot')
    def blocks(x):
        return sorted([b for s in x['segments'] if s['same'] and s['owner']==[0,0] and not s['expandable']
                       for _,b,state in s['blocks'] if state=='inactive'],reverse=True)
    sizes=blocks(u)
    largest,second=sizes[:2]
    physical=u['free']
    inp=B+512 if rank else 0
    target=2*B+112+512
    # All fresh physical allocations may share a single reserved 1 GiB margin.
    pool=sizes.copy()
    budget=max(0,physical-GiB)
    if physical<GiB//2:
        pool=[]
    def allocate(need):
        nonlocal budget
        if need==0:
            return True
        fits=[b for b in pool if b>=need]
        if fits:
            p=min(fits)
            pool.remove(p)
            pool.append(p-need)
            return True
        if budget>=need:
            budget-=need
            return True
        return False
    ok_in=allocate(inp)
    max_left=max(pool,default=0)
    ok=ok_in and allocate(target)
    # Relax headroom, padding and placement. Allow perfect splitting and an
    # arbitrarily sized single unreserved block. Do not merge live segments.
    opt=sorted(sizes+[physical],reverse=True)
    possible=opt[0]>=2*B+rank*B or (opt[0]>=2*B and opt[1]>=rank*B)
    intact=sum(s['total'] for s in u['segments'] if not s['expandable'] and s['owner']==[0,0]
               and len(s['blocks'])==1 and s['blocks'][0][1:]==[s['total'],'inactive'])
    return dict(run=n,device=6+rank,step=step,steady=int(step>4),input_need=inp,output_need=target,
              physical_free=physical,largest=largest,second=second,large_blocks=sum(b>=B for b in sizes),
              remaining_max=max_left,admit=int(ok),optimistic=int(possible),after_largest=blocks(v)[0],
              all_streams_intact_bytes=intact,before_us=u['cost_ns']/1000,after_us=v['cost_ns']/1000)


def main(verify):
    src=read()
    final=boundary(src['final.log'])
    data,summary,ref=[],[],{}
    last=''
    for n in ('cap1','cap2'):
        a,b=check_run(src,n,ref)
        check(last<=a<b<=final,'concurrent or unfinished')
        last=b
        for rank in (0,1):
            events=list(map(json.loads,src[f'{n}/capacity{rank}.jsonl'].splitlines()))
            check(len(events)==14 and all(l['after']['time_ns']<r['before']['time_ns'] for l,r in zip(events,events[1:])),'samples')
            group=[row(n,rank,i,r) for i,r in enumerate(events,1)]
            data.extend(group)
            g=group[4:]
            summary.append(dict(run=n,device=6+rank,steady=len(g),eligible=sum(r['admit'] for r in g),
                optimistic=sum(r['optimistic'] for r in g),warm_eligible=sum(r['admit'] for r in group[:4]),
                **{k+'_'+fn.__name__:fn(r[k] for r in g) for k in
                   ('physical_free','largest','second','remaining_max','all_streams_intact_bytes','before_us','after_us') for fn in (min,max)}))
    for name,rows in [('capacity',data),('summary',summary)]:
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        p=ROOT/(name+'.csv')
        if verify or p.exists():
            check(p.read_bytes()==buf.getvalue().encode(),p)
        else:
            with p.open('xb') as f:
                f.write(buf.getvalue().encode())
    print('CAPACITY_OK',len(data),'calls,',2*len(data),'snapshots. Warmups included.')
    print('Eligible steady steps:',[(r['run'],r['device'],r['eligible']) for r in summary])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    main(parser.parse_args().check)
