"""Load only the two modified PyTorch files and the established control overlay."""
import os
import sys
import runpy
import importlib.util
from pathlib import Path
if "LOCAL_RANK" in os.environ:
    base=Path(__file__).resolve().parent
    runpy.run_path(str(base.parent/"overlay"/"sitecustomize.py"))
    class PyTorchOverlay:
        @staticmethod
        def find_spec(fullname,path=None,target=None):
            if fullname in ("torch.autograd.profiler","torch.distributed.distributed_c10d"):
                src=base.joinpath(*fullname.split(".")[1:]).with_suffix(".py")
                return importlib.util.spec_from_file_location(fullname,src)
    sys.meta_path.insert(0,PyTorchOverlay())
