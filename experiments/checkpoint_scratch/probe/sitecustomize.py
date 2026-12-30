import os, runpy, sys
runpy.run_path("overlay/sitecustomize.py")
if os.path.basename(sys.argv[0])=="train.py" and "LOCAL_RANK" in os.environ:
    try:
        from measure import install
        install()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(78)
