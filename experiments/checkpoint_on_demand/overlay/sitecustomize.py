"""Resolve a single PyTorch source file from this experiment's private directory."""
import os
import sys
if os.environ.get("Q67_CKPT_FILE") and "LOCAL_RANK" in os.environ:
    import importlib.util
    class CheckpointSource:
        @staticmethod
        def find_spec(fullname,path=None,target=None):
            if fullname=="torch.utils.checkpoint":
                return importlib.util.spec_from_file_location(fullname,os.environ["Q67_CKPT_FILE"])
    if "torch.utils.checkpoint" in sys.modules:os._exit(79)
    sys.meta_path.insert(0,CheckpointSource())

if os.getenv("TORCH_NPU_GRAD_BRANCH") and "LOCAL_RANK" in os.environ:
    try:
        import gradient_branch
        gradient_branch.install()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(80)
