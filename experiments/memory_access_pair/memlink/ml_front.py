"""A single bootstrap, preserving the frozen checkpoint loader and original profile schedule."""
import atexit
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


CKPT = "ee8d4c2cbfb9091e30d9a3e8e940ff47385378c8a41216bc9997dca2cbbe8c4d"
HOOK = "4ad5c8a4a7753aa3f69f8b55df83557879e3c25b65b8c81dc507ce97be0fdf4e"
PTA = "d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75"
TRAIN = "dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc"
METRIC = "ACL_AICORE_MEMORY_ACCESS"
CHECKPOINT = "overlay/checkpoint_scratch.py"
ROOT_HOOK = "overlay/sitecustomize.py"
ROOT_ELF = "addr_pkg/torch_npu/lib/libtorch_npu.so"
RUNS = {"ab": ("ml1a", "ml1b", "ml2b", "ml2a"), "bp": ("mp1b", "mp1p", "mp2p", "mp2b")}


def expect(ok, *info):
    if not ok:
        raise RuntimeError(*info)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for buf in iter(lambda: fp.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def flags(arm):
    expect(arm in ("a", "b", "p"), "unknown arm", arm)
    side, private = int(arm != "a"), int(arm == "p")
    return {"TORCH_NPU_CKPT_SIDE_BOUND": str(side * 2), "TORCH_NPU_CKPT_SIDE_STREAM": str(side),
            "TORCH_NPU_HCCL_STAGE_INPUT": str(side), "TORCH_NPU_HCCL_STAGE_AUDIT": "0",
            "TORCH_NPU_CKPT_PRIVATE": str(private), "TASK_QUEUE_ENABLE": "1",
            "MULTI_STREAM_MEMORY_REUSE": "1", "ASCEND_RT_VISIBLE_DEVICES": "6,7",
            **{"TORCH_NPU_CKPT_" + key: "0" for key in
               "SIDE_AUDIT PROGRESS INTEGRAL REUSE_READY DEMAND SCRATCH EPOCH RETIRE FIRST_NODE".split()}}


def module_flags(arm):
    # PRIVATE internally enables its guarded dispatch mode. The corresponding user switches stay off.
    return {"_npu_ckpt_enable": arm != "a", "_npu_ckpt_bound": arm != "a",
            "_private_only": arm == "p", "_npu_ckpt_audit": False, "_int_enabled": arm == "p",
            "_reuse_ready": False, "_int_demand": arm == "p", "_scratch": False, "_epoch": False,
            "_retire": False, "_npu_ckpt_progress": None}


def verify_module(root, arm, mod):
    expect(mod is not None and Path(mod.__file__).resolve() == root / CHECKPOINT, "checkpoint module")
    expect(sha(mod.__file__) == CKPT, "checkpoint hash")
    expected = module_flags(arm)
    for key, val in expected.items():
        expect(getattr(mod, key) is val, "checkpoint flag", key)
    return expected


def hook(p, calls):
    original = p.profile

    def measured(*args, **kwargs):
        expect(not calls and "experimental_config" not in kwargs, "unexpected profiler invocation")
        kwargs["experimental_config"] = p._ExperimentalConfig(
            profiler_level=p.ProfilerLevel.Level2, aic_metrics=p.AiCMetrics.MemoryAccess)
        result = original(*args, **kwargs)
        calls.append(1)
        return result

    p.profile = measured


def install(entry):
    root = Path.cwd().resolve()
    arm = os.environ["Q67_MEMORY_ARM"]
    rank = int(os.environ["LOCAL_RANK"])
    expect(os.environ.get("JD_MODE") == "probe" and "--profile" in sys.argv, "wrong mode")
    expect(rank in (0, 1) and os.environ["RANK"] == str(rank) and os.environ["WORLD_SIZE"] == "2", "ranks")
    expect(Path(entry).resolve() == root / "memlink/sitecustomize.py", "bootstrap path")
    expect(Path(__file__).resolve() == root / "memlink/ml_front.py", "front path")
    expect(Path(sys.argv[0]).resolve() == root / "workload/train.py" and sha(sys.argv[0]) == TRAIN, "train")
    expect(Path(os.environ["Q67_CKPT_FILE"]).resolve() == root / CHECKPOINT, "checkpoint selection")
    expect(sha(CHECKPOINT) == CKPT and sha(ROOT_HOOK) == HOOK, "frozen overlay")
    expect(not os.getenv("TORCH_NPU_GRAD_BRANCH"), "unrelated hook")
    expect(all(os.getenv(k) == v for k, v in flags(arm).items()), "runtime switches")
    folder = Path(sys.argv[sys.argv.index("--output-dir") + 1]).resolve()
    expect(folder.parent == root and folder.name.endswith(arm)
           and any(folder.name in names for names in RUNS.values()), "output directory")
    # Same hook as obs/sitecustomize.py. It must run before importing torch_npu or torch.
    runpy.run_path(str(root / ROOT_HOOK))
    import torch_npu
    expect(Path(torch_npu.__file__).resolve() == root / "addr_pkg/torch_npu/__init__.py", "PTA package")
    calls = []
    hook(torch_npu.profiler, calls)

    def finish():
        try:
            expect(calls == [1], "profile call count", calls)
            # Never import checkpoint just to manufacture a successful proof.
            mod = sys.modules.get("torch.utils.checkpoint")
            attrs = verify_module(root, arm, mod)
            actual = {k: os.getenv(k) for k in flags(arm)}
            expect(actual == flags(arm), "changed runtime switches")
            info = {"run":folder.name, "rank":rank, "arm":arm, "calls":len(calls), "mode":"probe",
                    "metric":METRIC, "level":"Level2", "flags":actual, "module_flags":attrs,
                    "checkpoint":Path(mod.__file__).resolve().relative_to(root).as_posix(),
                    "checkpoint_sha256":sha(mod.__file__), "loader_sha256":sha(ROOT_HOOK),
                    "site_sha256":sha(entry), "front_sha256":sha(__file__)}
            with (folder / f"rank{rank:03d}" / "memlink.json").open("x", encoding="utf8") as f:
                json.dump(info, f, indent=2, sort_keys=True)
                f.write("\n")
            print("MEMLINK_OK", rank, arm, METRIC, flush=True)
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(84)

    atexit.register(finish)
