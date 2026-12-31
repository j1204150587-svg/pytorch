"""Pinned design of the isolated output-slot experiment. No training imports."""
from hashlib import sha256
from pathlib import Path

ELF = "cc3bf1add132ec7a8fdf8a8950ebed29820d29e04abcad2621ee1b6c97f1fe64"
CPUS = ([242,248,252,253,254,255,257,259],[262,263,265,268,269,270,275,276])
SHIFT = 112
CASE = 3_009_491_280
SIZES = (CASE,)
SETTINGS = {
    "WORLD_SIZE":"2","LOCAL_WORLD_SIZE":"2","ASCEND_RT_VISIBLE_DEVICES":"6,7",
    "HCCL_OP_EXPANSION_MODE":"HOST","TASK_QUEUE_ENABLE":"1","MULTI_STREAM_MEMORY_REUSE":"1",
    "PER_STREAM_QUEUE":"0","NPU_EXPERIMENT_GUARDED_D2D":"0","NPU_EXPERIMENT_D2D_RECORD_SRC":"0",
    "TORCH_NPU_QUEUE_NOTIFY_FULL_ONLY":"0","NPU_DYNAMIC_REBASE_FORWARD":"0",
    "NPU_DYNAMIC_REBASE_INDICES":"0",
}
TORCH = "2.10.0+cpu"
PTA = "2.10.0.post6+git38e483e.hstu5.default1"


def require(ok, *context):
    if not ok:
        raise RuntimeError(*context)


def code_hashes():
    root = Path(__file__).resolve().parent
    return {name:sha256((root/name).read_bytes()).hexdigest() for name in ("protocol.py","slot.py")}


def blocks():
    for order in range(4):
        for arm in (("R","P1") if order%2==0 else ("P1","R")):
            yield "separate",CASE,order,arm,2,5


def geometry(rank,size,arm):
    require(rank in (0,1) and size==CASE and arm in ("R","P1"),"bad case")
    staged = int(rank==1 and arm=="P1")
    return dict(merged=0,staged=staged,recv512=SHIFT*staged,send512=0,
        send_alias=int(rank==0),pre_bytes=size*rank,back_bytes=size*staged,
        scratch_bytes=(2*size+SHIFT)*staged+size*rank)


def check_info(info,rank):
    require(info["rank"]==rank and info["device"]==f"npu:{rank}", "rank identity",info)
    require(info["cpus"]==CPUS[rank] and info["settings"]==SETTINGS,"runner mismatch",info)
    require(info["sha"]==ELF and info["torch"]==TORCH and info["pta"]==PTA, "library mismatch",info)
    require(info["sources"]==code_hashes(),"source mismatch")
