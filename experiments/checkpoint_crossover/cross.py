"""A diagnostic-only monitoring tool. Never used for steady or Level0 runs."""
import ctypes as ct
import json, os, sys, hashlib, threading
from pathlib import Path
from types import CodeType

M=sys.monitoring
TOOL=4
cols="wall mono cpu core voluntary involuntary size enabled running cycles inst front back l1i l1d end".split()
P=ct.PyDLL(str(Path("probe/self.so").resolve()))
P.snapshot.argtypes=[ct.POINTER(ct.c_uint64)]
P.close_group.restype=None
Read=ct.c_uint64*16
key=os.environ['CROSS_LABEL']
mask=json.loads(Path('labels.json').read_bytes())[key]
records=[]
cp=None
item=None
fields=('visits','scratch_write','join','unexpected','fallback','calls','demand_activated')
def check(ok,msg):
    if not ok:raise ValueError(msg)
def snap():
    buf=Read()
    err=P.snapshot(buf)
    if err:raise OSError(err,os.strerror(err))
    return list(buf)

def line(code,n):
    global cp,item
    if n==205 and cp is None:
        import torch.utils.checkpoint as ck
        cp=ck
        check(cp._npu_ckpt_enable and cp._npu_ckpt_bound and cp._npu_ckpt_audit and not cp._epoch,"policy")
        check(Path(cp.__file__).resolve()==Path('overlay/checkpoint_scratch.py').resolve(),'source')
        rc=P.open_group()
        if rc:raise OSError(rc,os.strerror(rc))
    elif n==229:
        check(item is None,'nested measurement')
        k=len(records)
        item=dict(step=k,label=mask[k],previous=int(cp._scratch))
        item['before']=snap()
    elif n==231 and 'after' not in item:
        item['after']=snap()
    elif n==250 and item is not None and 'active' not in item:
        # One policy only. This is the diagnostic arm assignment, after all input work.
        check(getattr(cp._npu_ckpt_tls,'parent',None) is None,'live checkpoint')
        active=item['label'] if key.endswith('x') else int(key.endswith('s'))
        cp._scratch=cp._int_enabled=cp._int_demand=bool(active)
        item['active']=active
        item['base']=[cp._npu_ckpt_counts.get('integer_'+k,0) for k in fields]
    elif n==251 and item is not None and 'forward' not in item:
        item['forward']=snap()
    elif n==258 and item is not None and 'backward' not in item:
        item['backward']=snap()
    elif n==263 and item is not None and 'done' not in item:
        item['done']=snap()
        start=item.pop('base')
        counts=[cp._npu_ckpt_counts.get('integer_'+k,0)-a for k,a in zip(fields,start)]
        for k,v in zip(('visits','writes','joins','unexpected','fallback','calls','activated'),counts):
            item[k]=v
        check(counts==[868*item['active'],28*item['active'],56*item['active'],0,0,112*item['active'],28*item['active']],('hits',counts,item['step']))
    elif n==280 and item is not None:
        check(all(k in item for k in ('before','after','forward','backward','done','active','writes')),list(item))
        records.append(item)
        item=None
    elif n==292 and cp is not None:
        P.close_group()
        f=sys._getframe(1).f_locals
        check(len(records)==60 and f['args'].warmup_steps==10 and f['model'].global_steps==60,len(records))
        meta=dict(rank=f['rank'],tid=threading.get_native_id(),warm=10,columns=cols,run=key,steps=records)
        with (f['rank_dir']/'cross.json').open('x') as fp:json.dump(meta,fp,indent=1)
        print('COUNTERS_OK',key,f['rank'],len(records),flush=True)
        cp=None

def enable():
    check(os.getenv("JD_MODE")=="phase","never enable on timed runs")
    prior=sys.getprofile()
    check(prior is not None and prior.__module__=='observe','missing stage observer')
    def hook(frame,event,arg):
        code=frame.f_code
        if event=='call' and code.co_name=='<module>' and code.co_filename.endswith('/workload/train.py'):
            prior(frame,event,arg)
            check(hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest()=='dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc','entry')
            [run]=[k for k in code.co_consts if isinstance(k,CodeType) and k.co_name=='run']
            M.use_tool_id(TOOL,'independent within-process comparison')
            M.register_callback(TOOL,M.events.LINE,line)
            M.set_local_events(TOOL,run,M.events.LINE)
    sys.setprofile(hook)
