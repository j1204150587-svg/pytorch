"""Only the two workers of an explicit MemoryAccess probe install this hook."""
import os
import sys

if "LOCAL_RANK" in os.environ and os.path.basename(sys.argv[0]) == "train.py" and "Q67_MEMORY_ARM" in os.environ:
    try:
        from ml_front import install
        install(__file__)
    except BaseException:
        import traceback
        traceback.print_exc()
        # site.py normally reports and swallows errors in sitecustomize.
        os._exit(83)
