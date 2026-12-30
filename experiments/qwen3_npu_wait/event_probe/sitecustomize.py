"""Load the probe only in local worker processes, then install the original overlay."""
import os

if "LOCAL_RANK" in os.environ and os.getenv("Q67_PROBE_DIR"):
    try:
        import ctypes
        import runpy
        import sys
        from pathlib import Path

        root = Path(os.environ["Q67_PROBE_DIR"])
        if "torch" in sys.modules or "torch_npu" in sys.modules:
            raise RuntimeError("probe must load before torch_npu")
        # Do not export LD_PRELOAD to torchrun, shells, compilers or other jobs.
        _probe = ctypes.CDLL(str(root / "libq67_probe.so"), mode=ctypes.RTLD_GLOBAL)
        os.environ["Q67_PROBE_ORIGINAL"] = os.environ["Q67_CKPT_FILE"]
        os.environ["Q67_CKPT_FILE"] = str(root / "checkpoint_entry.py")
        runpy.run_path(str(root.parent / "overlay" / "sitecustomize.py"))
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(84)
