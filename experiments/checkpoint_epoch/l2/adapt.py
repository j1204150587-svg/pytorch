"""Load the pinned Level2 parser and checks. No source files or bytecode are written."""
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/"Qwen3-MoE-Infra67-scratch"
PIN = {
    "ingest": "aa791efc88cbed2b1933d58d753e9fe4432d22aeeb24184f072d6e218be13ae1",
    "windows": "8c9e4de69881d09aa1afe6f4b8a92b2a78e23c00d842fbda07b8512a74248a12",
    "review": "504942fa33323e39c65d8fe7e90164ce1d8ee4d7b6b2939cde0930707668f695",
    "costs": "2c814c6bd063acb6ba43a883ab780d405bc5be041ad6e5268cd6dadeed055d30",
    "analyze": "bd24115950d8637359f4bd878ee20f27b32bb81967d1a7837d4c9a1b5781a087",
}
PAIRS = (("ds","dt","ST"),("d2s","d2t","TS"))
REPEAT = (("ds","d2s","SS"),("dt","d2t","TT"))


def load(name, changes=()):
    path = OLD/"l2"/(name+".py")
    data = path.read_bytes()
    if sha256(data).hexdigest()!=PIN[name]:
        raise ValueError("dependency drift",path)
    source = data.decode("utf8")
    for old,new in changes:
        if source.count(old)!=1:
            raise ValueError("ambiguous adaptation",path,old)
        source = source.replace(old,new)
    key = name if name!="analyze" else "_scratch"
    mod = sys.modules[key] = ModuleType(key)
    mod.__file__ = str(path)
    exec(compile(source, str(path), "exec"), vars(mod))
    return mod


ingest = load("ingest")
HISTORY = ingest.RUNS
ingest.RUNS = ("ds","dt","d2t","d2s")
# Same placement, two joins and first input wait. Only S has the inverse wait.
windows = load("windows",[
    ('{"B":0,"E":1,"S":2}[arm]', '{"B":0,"E":1,"S":2,"T":1}[arm]'),
    ('if arm == "S":', 'if arm in ("S","T"):'),
    ('k["linear"] if arm=="S" else div','k["linear"] if arm in ("S","T") else div'),
    ('fill if arm=="S" else src','fill if arm in ("S","T") else src'),
])
windows.MOVED["T"] = windows.MOVED["S"]
review = load("review")
old_pairs = '("db","ds","BS"),("d2b","d2s","SB")'
costs = load("costs",[(old_pairs,repr(PAIRS)[1:-1])])
# Use exactly the original rank reader, aggregation and report writer. Map both
# counterfactual comparisons to S minus T for timing, T minus S for counts.
base = load("analyze",[
    ('wait_delta = 252 if right=="de" else 336', 'wait_delta = -84'),
    ('(("event_wait",wait_delta),("wait_api",wait_delta))',
     '(("event_wait",wait_delta),("wait_api",wait_delta),("event_record",-252),("record_api",-252))'),
    (old_pairs,repr(PAIRS)[1:-1]),
    ('("db","d2b","BB"),("ds","d2s","SS")',repr(REPEAT)[1:-1]),
    ('order in ("BB","SS")','order in ("SS","TT")'),
    ('bs_sb_kernel_union_shorter','st_ts_kernel_union_shorter'),
    ('bs_sb_first_window_shorter','st_ts_first_window_shorter'),
    ('bs_sb_second_window_shorter','st_ts_second_window_shorter'),
])
base.SAME += ("stream",)
base.METRICS += ("source_wait_ms","first_source_wait_ms","inverse_source_wait_ms",
                 "input_to_linear_ms","sort_to_gather2_free_ms")
