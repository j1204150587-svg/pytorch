"""Per-caller PMU for the original Python c10d API. No operation is wrapped."""
import ctypes as c
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import threading
from types import CodeType


TRAIN_SHA = "dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc"
API = "torch.distributed.distributed_c10d"
NAME = "all_gather_into_tensor"
COLS = "wall mono cpu core voluntary involuntary size enabled running cycles inst front back l1i l1d end".split()
CONFIG = ("TORCH_NPU_HCCL_STAGE_INPUT", "TORCH_NPU_HCCL_STAGE_OUTPUT",
          "TORCH_NPU_HCCL_STAGE_AUDIT", "TORCH_NPU_CKPT_SIDE_STREAM",
          "TORCH_NPU_CKPT_SIDE_BOUND", "TORCH_NPU_CKPT_SIDE_AUDIT",
          "TORCH_NPU_CKPT_INTEGRAL", "TORCH_NPU_CKPT_REUSE_READY",
          "TORCH_NPU_CKPT_PROGRESS", "TORCH_NPU_CKPT_DEMAND",
          "MULTI_STREAM_MEMORY_REUSE", "HCCL_OP_EXPANSION_MODE")
M = sys.monitoring
TOOL = 3
TOTAL = 5
P = c.PyDLL(str(Path(__file__).with_name("self.so").resolve()))
P.snapshot.argtypes = [c.POINTER(c.c_uint64)]
P.close_group.restype = None
READ = c.c_uint64 * len(COLS)
records = [(READ(), READ()) for _ in range(TOTAL)]
step = done = 0
pending = False
target = None
meta = {}


def require(ok, msg):
    if not ok:
        raise RuntimeError("lookup PMU " + msg)


def check(rc):
    if rc:
        raise OSError(rc, os.strerror(rc))


def on_entry(code, offset):
    global pending
    require(not pending and done < TOTAL and step == done + 1, "unexpected all-gather entry")
    pending = True
    check(P.snapshot(records[done][0]))


def on_exit(code, offset, _):
    global pending, done
    check(P.snapshot(records[done][1]))
    require(pending, "missing all-gather entry")
    done += 1
    pending = False


def on_line(code, line):
    # Only gate on the pinned run() control lines. No frame locals or Tensor reads.
    global target, step
    if line == 205:
        original = inspect.unwrap(getattr(sys.modules[API], NAME))
        target = original.__code__
        source = Path(target.co_filename)
        require(target.co_name == NAME and source.name == "distributed_c10d.py", "unexpected c10d code")
        meta.update(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    firstlineno=target.co_firstlineno, tid=threading.get_native_id())
        check(P.open_group())
        M.set_local_events(TOOL, target, M.events.PY_START | M.events.PY_RETURN)
    elif line == 221:
        require(target is not None and done == step and not pending, "not one all-gather per step")
        step += 1
    elif line == 292:
        P.close_group()
        M.set_local_events(TOOL, target, 0)
        M.set_local_events(TOOL, code, 0)
        require(done == step == TOTAL and not pending, "incomplete inspect run")
        meta["steps"] = [dict(step=i, start=list(a), stop=list(b))
                         for i, (a, b) in enumerate(records, 1)]
        root = Path(sys.argv[sys.argv.index("--output-dir") + 1])
        path = root / f"rank{meta['rank']:03d}" / "pmu.json"
        with path.open("x", encoding="utf-8") as out:
            json.dump(meta, out, indent=1)
        print("LOOKUP_COUNTERS", done, meta["rank"], meta["lookup"], flush=True)


def setup(frame, event, arg):
    code = frame.f_code
    if (event != "call" or code.co_name != "<module>" or
            Path(code.co_filename).parts[-2:] != ("workload", "train.py")):
        return
    sys.setprofile(None)
    require(hashlib.sha256(Path(code.co_filename).read_bytes()).hexdigest() == TRAIN_SHA, "train.py changed")
    [run] = [k for k in code.co_consts if isinstance(k, CodeType) and k.co_name == "run"]
    M.use_tool_id(TOOL, "c10d caller PMU")
    M.register_callback(TOOL, M.events.LINE, on_line)
    M.register_callback(TOOL, M.events.PY_START, on_entry)
    M.register_callback(TOOL, M.events.PY_RETURN, on_exit)
    M.set_local_events(TOOL, run, M.events.LINE)


def install():
    env = os.environ
    lookup = env["TORCH_NPU_HCCL_STAGE_LOOKUP"]
    rank = int(env["RANK"])
    require(env["JD_MODE"] == "inspect" and lookup in ("0", "1"), "wrong mode")
    require(env["WORLD_SIZE"] == "2" and rank in (0, 1) and rank == int(env["LOCAL_RANK"])
            and env["ASCEND_RT_VISIBLE_DEVICES"] == "6,7", "wrong ranks or devices")
    for flag, value in (("--warmup-steps", "2"), ("--measure-steps", "3")):
        require(sys.argv[sys.argv.index(flag) + 1] == value, "inspect requires 2+3 steps")
    require("--profile" not in sys.argv and sys.getprofile() is None, "profiling conflict")
    meta.update(rank=rank, device=6 + rank, warm=2, lookup=int(lookup), train_sha256=TRAIN_SHA,
                config={k: env.get(k) for k in CONFIG}, api=API + "." + NAME, columns=COLS)
    sys.setprofile(setup)
