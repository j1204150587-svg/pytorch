"""Read-only Python 3.12 line observer, restricted to the two inspect workers."""
import os
import sys


def install():
    import atexit
    import hashlib
    import inspect
    import json
    from pathlib import Path
    import runpy
    import threading
    import traceback
    from types import CodeType
    import weakref

    expected = {
        "utils": "5e2c90f89ecabe2bd70ae807988ef1aa01f2aeb380ccdf4f749725335b1d871f",
        "train": "dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc",
        "engine": "e5d1e2642302fc092994dd4a4712a0d4c62c3541c632dcd93528281fd40dd1ec",
        "bf16": "6d7a7278e0b61fcc574b17962b9f10a8a1707ce2adefc6f24a78bc4b2477b21a",
        "overlay": "4ad5c8a4a7753aa3f69f8b55df83557879e3c25b65b8c81dc507ce97be0fdf4e",
        "checkpoint": "48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd",
    }
    rank = int(os.environ["LOCAL_RANK"])
    report = dict(schema=1,rank=rank,world=int(os.environ["WORLD_SIZE"]),
                  run=Path(sys.argv[sys.argv.index("--output-dir")+1]).name,
                  hashes={},visits=[],records=[],errors=[],completed=False)
    output = Path(sys.argv[sys.argv.index("--output-dir")+1])/f"rank{rank:03d}"/"update.json"
    tool = 3
    mon = sys.monitoring
    labels = {}
    refs = []
    step = -1
    written = False
    # Opaque process-local tokens for StorageImpl. Never visit device data.
    # Continuity requires a live tensor generation too, not token reuse alone.
    key = os.urandom(32)
    stores = {}

    def failure(stage,exc):
        # Do not retain exceptions, frames, repr(tensor) or raw pointer values.
        err = dict(stage=stage,step=step,error=type(exc).__name__,
                   trace=[[Path(t.filename).name,t.name,t.lineno] for t in traceback.extract_tb(exc.__traceback__)])
        if isinstance(exc,AttributeError):
            err["attribute"] = exc.name
        if isinstance(exc,KeyError) and exc.args and type(exc.args[0]) is str and exc.args[0].isidentifier():
            err["field"] = exc.args[0]
        report["errors"].append(err)
        print("UPDATE_PROBE_ERROR",rank,err,flush=True)

    def save():
        nonlocal written
        if written:
            return
        try:
            with output.open("x",encoding="utf8",newline="\n") as f:
                json.dump(report,f,allow_nan=False,separators=(",",":"))
                f.write("\n")
            written = True
            print("UPDATE_PROBE",rank,len(report["records"]),len(report["errors"]),flush=True)
        except Exception as exc:
            failure("save",exc)

    def guard(name,path):
        value = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        report["hashes"][name] = value
        if name in expected and value!=expected[name]:
            raise ValueError(name)

    def generation(tensor):
        # Compare identity, never tensor equality. Only weak references survive a callback.
        for i,ref in enumerate(refs,1):
            if ref() is tensor:
                return i
        refs.append(weakref.ref(tensor))
        return len(refs)

    def meta(t,anchor):
        s = t.untyped_storage()
        token = hashlib.blake2b(str(s._cdata).encode(),key=key,digest_size=16).digest()
        size = t.element_size()
        return dict(generation=generation(t),storage=stores.setdefault(token,len(stores)+1),
                    same_storage=s._cdata==anchor.untyped_storage()._cdata,
                    same_impl=t._cdata==anchor._cdata,version=t._version,
                    device=str(t.device),dtype=str(t.dtype),contiguous=t.is_contiguous(),
                    capacity=s.nbytes(),offset=t.storage_offset()*size,bytes=t.numel()*size,
                    shape=list(t.shape),stride=list(t.stride()))

    def enable(kind,code,source):
        guard(source,code.co_filename)
        labels[code] = kind
        mon.set_local_events(tool,code,mon.events.LINE)

    def setup_engine(f):
        engine = f["model"]
        opt = engine.optimizer
        report.update(worker=f["rank"],engine=type(engine).__name__,optimizer=type(opt).__name__,
                      base=type(opt.optimizer).__name__,warm=f["args"].warmup_steps,
                      measured=f["args"].measure_steps,python=list(sys.version_info[:3]))
        if f["rank_dir"].resolve()!=output.parent.resolve():
            raise ValueError("output")
        for method in ("allreduce_bucket","allreduce_and_copy"):
            enable(method,inspect.unwrap(getattr(engine,method)).__code__,"engine")
        for method in ("step","update_lp_params"):
            enable(method,inspect.unwrap(getattr(opt,method)).__code__,"bf16")

        g=inspect.unwrap(opt.step).__globals__
        calc=inspect.unwrap(g["get_global_norm_of_tensors"]).__code__
        norm,=[x for x in calc.co_consts if isinstance(x,CodeType) and x.co_name=="_norm_tensors"]
        enable("norm",norm,"utils")
        enable("clip",inspect.unwrap(g["clip_tensors_by_global_norm"]).__code__,"utils")

    def snapshot(kind,line,frame):
        nonlocal step
        f=frame.f_locals
        if kind in ("clip","norm"):
            # A line event precedes the statement. No tensor contents or device synchronization.
            opt_frame=frame
            while opt_frame and labels.get(opt_frame.f_code)!="step":
                opt_frame=opt_frame.f_back
            if opt_frame is None:
                raise ValueError("missing active optimizer")
            opt=opt_frame.f_locals["self"]
            flat=opt.fp32_groups_gradients_flat[0]
            row=dict(step=step,kind=kind,line=line,version=flat._version,
                     storage=meta(flat,flat)["storage"],thread=threading.get_native_id())
            if line in (927,987):
                t=f["t"]
                row.update(item=meta(t,flat),index=f.get("i"),view=t._is_view())
            if line==987:
                coef=f["clip_coef"]
                row.update(coef=meta(coef,coef),graph=f["use_graph"])
            report["visits"].append(row)
            return
        if kind=="run":
            if line==205:
                setup_engine(f)
            if line==229:
                step=f["step"]
            engine=f["model"]
            opt=engine.optimizer
        elif kind in ("allreduce_bucket","allreduce_and_copy"):
            engine=f["self"]
            opt=engine.optimizer
        else:
            opt=f["self"]
        row=dict(step=step,fn=kind,line=line,pc=frame.f_lasti,thread=threading.get_native_id())
        report["records"].append(row)
        row["groups"]=[len(opt.fp32_groups_gradients_flat),len(opt.fp32_groups_gradient_flat_partition),
                       len(opt.fp32_groups_flat_partition),len(opt.bf16_groups_flat)]
        flat=opt.fp32_groups_gradients_flat[0]
        part=opt.fp32_groups_gradient_flat_partition[0]
        hp=opt.fp32_groups_flat_partition[0]
        lp=opt.bf16_groups_flat[0]
        row.update(flat=meta(flat,flat),part=meta(part,flat),hp=meta(hp,hp),lp=meta(lp,lp))
        if kind=="run":
            row.update(global_steps=engine.global_steps,skipped=engine.skipped_steps)
        elif kind=="allreduce_bucket":
            world=f.get("dp_world_size")
            factor=engine._config.gradient_predivide_factor
            average=engine.gradient_average
            prescale=getattr(engine._config,"prescale_gradients",None)
            if type(factor) not in (int,float) or type(world) not in (int,float,type(None)) or \
                    type(average) not in (int,bool) or type(prescale) not in (bool,type(None)):
                raise TypeError("non-scalar reduction controls")
            row.update(world=world,predivide=factor,gradient_average=average,prescale=prescale,
                       comm_dtype=str(engine.communication_data_type),count=len(f["bucket"]))
            if line==3495:
                row["scale"]=factor/world
            for k in ("tensor","tensor_to_allreduce"):
                if k in f:
                    row[k]=meta(f[k],flat)
            if len(f["bucket"])==1:
                row["input"]=meta(f["bucket"][0],flat)
        elif kind=="allreduce_and_copy":
            row.update(count=len(f["small_bucket"]),buf=meta(f["buf"],flat),synced=meta(f["synced"],flat),
                       allreduced=meta(f["allreduced"],flat))
        elif kind=="step":
            param=f["param_partition"]
            row.update(parameter=meta(param,hp),gradient=meta(param.grad,flat),
                       gradient_partition=meta(f["grad_partition"],flat))
        else:
            pid=f["partition_id"]
            row.update(partition_id=pid,source=meta(f["fp32_partition"],hp),
                       destination=meta(f["bf16_partitions"][pid],lp))
        if kind=="run" and line==292:
            report.update(completed=True,global_steps=engine.global_steps,skipped=engine.skipped_steps)
            save()

    watch = {"norm":(927,), "clip":(987,988), "run":(205,229,292), "allreduce_bucket":(3484,3490,3492,3495,3497,3498,3500,3501,3503),
             "allreduce_and_copy":(3508,), "step":(335,), "update_lp_params":(458,460)}

    def trace(code,line):
        kind=labels.get(code)
        if kind is None or line not in watch[kind]:
            return
        try:
            snapshot(kind,line,sys._getframe(1))
        except Exception as exc:
            failure(f"{kind}:{line}",exc)

    def start(frame,event,arg):
        code=frame.f_code
        if event!="call" or code.co_name!="<module>" or not code.co_filename.endswith("/workload/train.py"):
            return
        sys.setprofile(None)
        try:
            guard("train",code.co_filename)
            [run]=[c for c in code.co_consts if isinstance(c,CodeType) and c.co_name=="run"]
            mon.use_tool_id(tool,"q67 update metadata")
            mon.register_callback(tool,mon.events.LINE,trace)
            enable("run",run,"train")
        except Exception as exc:
            failure("train",exc)

    atexit.register(save)
    try:
        guard("observer",__file__)
        guard("overlay","overlay/sitecustomize.py")
        guard("checkpoint",os.environ["Q67_CKPT_FILE"])
        runpy.run_path("overlay/sitecustomize.py")
        sys.setprofile(start)
    except Exception as exc:
        failure("install",exc)
        raise


if (os.environ.get("JD_MODE")=="inspect" and "LOCAL_RANK" in os.environ
        and os.path.basename(sys.argv[0])=="train.py"):
    try:
        install()
    except Exception:
        # A broken overlay must never silently fall through to stock PyTorch.
        print("UPDATE_PROBE_INSTALL_FAILED",flush=True)
        os._exit(81)
