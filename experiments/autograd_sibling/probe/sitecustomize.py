"""Only the frozen inspect workers load this observer. No change to train.run."""
import os
import sys


def install():
    import atexit
    import hashlib
    import json
    from pathlib import Path
    import runpy
    from types import CodeType
    from sibling_trace import Snapshot, error

    root = Path(sys.argv[sys.argv.index("--output-dir")+1])
    rank = int(os.environ["LOCAL_RANK"])
    output = root / f"rank{rank:03d}" / "sibling.json"
    expected = {
        "train": "dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc",
        "overlay": "4ad5c8a4a7753aa3f69f8b55df83557879e3c25b65b8c81dc507ce97be0fdf4e",
        "checkpoint": "48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd",
    }
    report = dict(schema=1, rank=rank, world=int(os.environ["WORLD_SIZE"]), run=root.name,
                  hashes={}, visits=[], steps=[], errors=[], completed=False)
    mon = sys.monitoring
    tool = 3
    active = None
    written = False

    def failed(stage,exc):
        r=error(stage,exc)
        report["errors"].append(r)
        print("SIBLING_PROBE_ERROR",rank,r,flush=True)

    def save():
        nonlocal written
        if written:
            return
        try:
            with output.open("x",encoding="utf8",newline="\n") as f:
                json.dump(report, f, allow_nan=False, separators=(",",":"))
                f.write("\n")
            written = True
            os.write(1, f"SIBLING_PROBE rank={rank} steps={len(report['steps'])} errors={len(report['errors'])}\n".encode())
        except Exception as exc:
            failed("save",exc)

    def guard(key,path):
        h=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        report["hashes"][key]=h
        if expected.get(key,h)!=h:
            raise ValueError(key)

    def detach():
        nonlocal active
        if active is not None:
            old,active = active,None
            report["steps"].append(old.finish())

    def trace(code,line):
        nonlocal active
        if line not in (258,263,292):
            return
        try:
            local=sys._getframe(1).f_locals
            step=local["step"]
            # Python may emit a second LINE event on leaving a with block.
            if [step,line] in report["visits"]:
                return
            report["visits"].append([step,line])
            if line==258:
                if active is not None or step!=len(report["steps"]):
                    raise ValueError("step")
                if step==0:
                    import torch
                    path=sys.modules["torch.utils.checkpoint"].__file__
                    if Path(path).resolve()!=Path(os.environ["Q67_CKPT_FILE"]).resolve():
                        raise ValueError("not the registered overlay")
                    guard("checkpoint",path)
                    if output.parent.resolve()!=local["rank_dir"].resolve():
                        raise ValueError("output")
                    report.update(worker=local["rank"],warm=local["args"].warmup_steps,
                                  measured=local["args"].measure_steps,torch=torch.__version__,
                                  python=list(sys.version_info[:3]))
                active=Snapshot(sys.modules["torch"],step)
                active.attach(local["loss"].grad_fn)
            elif line==263:
                if active is None or active.step!=step:
                    raise ValueError("missing observation")
                detach()
            else:
                if active is not None:
                    raise ValueError("active graph at end")
                model=local["model"]
                report.update(completed=True,global_steps=model.global_steps,skipped=model.skipped_steps)
                save()
        except Exception as exc:
            failed(line,exc)
            detach()

    def start(frame,event,arg):
        code=frame.f_code
        if event!="call" or code.co_name!="<module>" or not code.co_filename.endswith("/workload/train.py"):
            return
        sys.setprofile(None)
        try:
            guard("train",code.co_filename)
            run,=[c for c in code.co_consts if isinstance(c,CodeType) and c.co_name=="run"]
            mon.use_tool_id(tool,"q67 sibling metadata")
            mon.register_callback(tool,mon.events.LINE,trace)
            mon.set_local_events(tool,run,mon.events.LINE)
        except Exception as exc:
            failed("train",exc)

    atexit.register(save)
    guard("site",__file__)
    guard("observer",Path(__file__).with_name("sibling_trace.py"))
    guard("overlay","overlay/sitecustomize.py")
    guard("checkpoint",os.environ["Q67_CKPT_FILE"])
    runpy.run_path("overlay/sitecustomize.py")
    sys.setprofile(start)


if (os.environ.get("JD_MODE")=="inspect" and "LOCAL_RANK" in os.environ
        and os.path.basename(sys.argv[0])=="train.py"):
    try:
        install()
    except Exception:
        import traceback
        traceback.print_exc()
        os._exit(81)
