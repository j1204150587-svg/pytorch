"""Pinned design of the isolated output-slot experiment. No training imports."""
from hashlib import sha256
from pathlib import Path

ELF = "cc3bf1add132ec7a8fdf8a8950ebed29820d29e04abcad2621ee1b6c97f1fe64"
CPUS = ([242,248,252,253,254,255,257,259],[262,263,265,268,269,270,275,276])
SHIFT = 112
CASE = 3_009_491_280
SIZES = (CASE, (1 << 30) + 336, (2 << 30) + 80)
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
    # No offset sweep. F0/F1 denote the rank that *uses* the scratch.
    for size in SIZES:
        main = size == CASE
        for order in range(4 if main else 2):
            arms = ("R","P","U")
            for arm in (arms if order%2 == 0 else reversed(arms)):
                yield "pair",size,order,arm,2 if main else 1,5 if main else 3
    for order in range(2):
        arms = ("R","F0","F1")
        for arm in (arms if order%2 == 0 else reversed(arms)):
            yield "fallback",CASE,order,arm,1,3


def geometry(rank,size,arm):
    require(rank in (0,1) and size in SIZES and arm in ("R","P","U","F0","F1"),"bad case")
    staged = arm in ("P","U") or arm=="F"+str(rank)
    separate = rank==1 and (not staged or arm=="P")
    merged = rank==1 and staged and arm!="P"
    offset = SHIFT if staged else 0
    send = (offset+size)%512 if merged else 0
    return dict(merged=int(merged),staged=int(staged),recv512=offset,send512=send,
        send_alias=int(merged or (rank==0 and not staged)),pre_bytes=size*rank,
        back_bytes=size*int(staged),scratch_bytes=(2*size+offset)*int(staged)+size*int(separate))


def check_info(info,rank):
    require(info["rank"]==rank and info["device"]==f"npu:{rank}", "rank identity",info)
    require(info["cpus"]==CPUS[rank] and info["settings"]==SETTINGS,"runner mismatch",info)
    require(info["sha"]==ELF and info["torch"]==TORCH and info["pta"]==PTA, "library mismatch",info)
    require(info["sources"]==code_hashes(),"source mismatch")
