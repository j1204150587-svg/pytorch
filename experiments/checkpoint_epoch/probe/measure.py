"""Measure Python caller cycles over the whole forward, not per operator."""
import ctypes as c
import hashlib,json,os,sys,threading
from types import CodeType
from pathlib import Path
P=c.PyDLL(str(Path("probe/self.so").resolve()))
P.snapshot.argtypes=[c.POINTER(c.c_uint64)]
P.close_group.restype=None
READ=c.c_uint64*16
COLS="wall mono cpu core voluntary involuntary size enabled running cycles inst front back l1i l1d end".split()
tool=3
M=sys.monitoring
items=[]
cur={}
ready=False

def sample():
    a=READ()
    ret=P.snapshot(a)
    if ret:raise OSError(ret,os.strerror(ret))
    return list(a)

def mark(code,line):
    global cur,ready
    if line==205 and not ready:
        ret=P.open_group()
        if ret:raise OSError(ret,os.strerror(ret))
        ready=True
    # A with statement also raises a LINE event at context exit.
    # Keep the first ordered entry only. No new frame until the next model call.
    if ((line==251 and not cur) or (line==258 and tuple(cur)==(251,)) or
            (line==263 and tuple(cur)==(251,258))):
        cur[line]=sample()
        if line==263:
            items.append(cur)
            cur={}
    if line==292 and ready:
        P.close_group()
        f=sys._getframe(1).f_locals
        assert len(items)==5 and f["model"].global_steps==5, (len(items),f["model"].global_steps, list(cur))
        info=dict(rank=f["rank"],tid=threading.get_native_id(),warm=f["args"].warmup_steps,columns=COLS,
                  steps=items,epoch=os.environ["TORCH_NPU_CKPT_EPOCH"],scratch=os.environ["TORCH_NPU_CKPT_SCRATCH"],side=os.environ["TORCH_NPU_CKPT_SIDE_STREAM"])
        with (f["rank_dir"]/"pmu.json").open("x") as fp:json.dump(info,fp,indent=1)
        print("SCRATCH_COUNTERS",len(items),f["rank"],flush=True)
        ready=False

def setup(frame,event,arg):
    code=frame.f_code
    if event=="call" and code.co_name=="<module>" and code.co_filename.endswith("/workload/train.py"):
        sys.setprofile(None)
        assert hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest()=="dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc"
        [run]=[k for k in code.co_consts if isinstance(k,CodeType) and k.co_name=="run"]
        M.use_tool_id(tool,"checkpoint caller PMU")
        M.register_callback(tool,M.events.LINE,mark)
        M.set_local_events(tool,run,M.events.LINE)
def install():
    assert os.environ["JD_MODE"]=="inspect"
    sys.setprofile(setup)
