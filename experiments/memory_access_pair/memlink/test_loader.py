"""Real PyTorch CPU import with a stub NPU profiler and the two archived launch hooks."""
import json
import os
from pathlib import Path
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace, ModuleType

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ml_front as f


def worker(arm, root, rank):
    folder = root / ("mp1p" if arm == "p" else "ml1"+arm)
    # The P fixture is the first order's second leg.
    os.chdir(root)
    os.environ.update(f.flags(arm))
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE="2",JD_MODE="probe",
                      TORCH_DEVICE_BACKEND_AUTOLOAD="0",Q67_MEMORY_ARM=arm,Q67_CKPT_FILE=str(root/f.CHECKPOINT))
    sys.argv = [str(root/"workload/train.py"),"--profile","--output-dir",str(folder)]
    (folder/f"rank{rank:03d}").mkdir(parents=True)
    sys.path.insert(0,str(root/"memlink"))
    sys.modules.pop("ml_front")
    original = lambda **kwargs: kwargs
    stub = ModuleType("torch_npu")
    stub.__file__ = str(root/"addr_pkg/torch_npu/__init__.py")
    stub.profiler = SimpleNamespace(profile=original,ProfilerLevel=SimpleNamespace(Level2="L2"),
                                    AiCMetrics=SimpleNamespace(MemoryAccess=f.METRIC),_ExperimentalConfig=original)
    sys.modules["torch_npu"] = stub
    spec = importlib.util.spec_from_file_location("sitecustomize",root/"memlink/sitecustomize.py")
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)
    import torch
    import torch.utils.checkpoint as mod
    f.expect(torch.__version__.startswith("2.10.0+cpu"),"use PyTorch 2.10 CPU for fixture")
    f.verify_module(root, arm, mod)
    got = stub.profiler.profile(schedule=["wait3", "active3"])
    f.expect(got == {"schedule":["wait3", "active3"],"experimental_config":{
        "profiler_level":"L2","aic_metrics":f.METRIC}}, "changed schedule")
    try:
        stub.profiler.profile()
    except RuntimeError as e:
        f.expect(e.args[0] == "unexpected profiler invocation","hook error")
    else:
        raise RuntimeError("accepted duplicate installation")


def run():
    outer = HERE.parents[1]
    epoch = outer / "Qwen3-MoE-Infra67-epoch" / "evidence"
    private = outer / "Qwen3-MoE-Infra67-private"
    with tempfile.TemporaryDirectory(dir=HERE.parent) as tmp:
        root = Path(tmp).resolve()
        for fpath in (f.CHECKPOINT,f.ROOT_HOOK,"workload/train.py","memlink/sitecustomize.py","memlink/ml_front.py"):
            base = private if fpath == f.CHECKPOINT else (HERE.parent if fpath.startswith("memlink/") else epoch)
            target = root / fpath
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(base/fpath,target)
        for arm in ("a","b","p"):
            for rank in (0,1):
                cmd = [sys.executable,"-I","-B","-X","utf8", str(HERE/"test_loader.py"),arm,str(root),str(rank)]
                subprocess.run(cmd,check=True)
                [result] = root.glob(f"*{arm}/rank{rank:03d}/memlink.json")
                info = json.loads(result.read_bytes())
                f.expect(info["checkpoint_sha256"] == f.CKPT and info["loader_sha256"] == f.HOOK
                         and info["module_flags"] == f.module_flags(arm) and info["calls"] == 1
                         and info["rank"] == rank, arm)
    print("MEMLINK_LOADER_OK (CPU PyTorch, simulated NPU profiler)")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        worker(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
    else:
        run()
