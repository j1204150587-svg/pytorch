"""Cross-check the frozen workload, worker identity, staged inputs and paired runs."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import re
import csv
import compare as c

c.ELF='d069d22a5d0f3447afb0d6b49b40a9b2a3c29e8b8ab316cba2b307fce0e40f75'
c.NAMES["sib"]="sib"
c.ARMS["sib"]="00000"
assert __debug__ and len(sys.argv)>1
ref={}
for n in sys.argv[1:]:
    assert n in ("obs1","obs2")
    result=c.read_run(Path('.'),n,'sib','inspect',ref)
    assert all(x>0 for x in result['rank_seconds'])
    for k in ("before","after"):
        t=Path(n+"."+k).read_text()
        assert "DEVICE_BUSY" not in t and t.count("No process in device")==2
        assert all(re.search(rf'^\s*3\s+{i}\s+{6+i}\s+{6+i}\s+Ascend910',t,re.M) for i in range(2))
    log=Path(n+".log").read_text(encoding="utf8",errors="replace")
    for line in ("POLICY default default 0 6,7","FIRST_NODE 0","SCRATCH_CONF 0","RETIRE_CONF 0","EPOCH_CONF 0",
                 "DEMAND 0","CHECKPOINT_SIDE 1 AUDIT 0 INTEGRAL 0","EVENT_REUSE 0 PROGRESS 0","ADDR_CONF INPUT 1 AUDIT 0",
                 "SIBLING_OBSERVER=1 ACTUAL_STAGE_AUDIT=1",c.ELF+"  addr_pkg/torch_npu/lib/libtorch_npu.so"):
        assert line in log,(n,line)
    assert re.search(r"^48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd  [^\n]*overlay/checkpoint_progress\.py$",log,re.M)
    hits=re.findall(r'NPU_STAGE_HIT device=1 bytes=3009491280 mod512=336 free=(\d+) slot=1',log)
    assert log.count("NPU_STAGE_HIT ")==len(hits)==5 and min(map(int,hits))>=512<<20
    rows=[x for x in csv.DictReader(Path("health.csv").open()) if x["run"]==n and x["worker"]]
    assert {x['worker'] for x in rows}=={'0','1'}
    assert {x['pid'] for x in rows}==set(re.findall(r"Process id:\s*(\d+)",Path(n+'.devices').read_text()))
    for rank in (0,1):
        root=Path(n)/f'rank00{rank}'
        assert log.count(f"SIBLING_PROBE rank={rank} steps=5 errors=0")==1
        rec=json.loads((root/'sibling.json').read_bytes())
        assert rec['completed'] and rec['worker']==rec['rank']==rank and rec['run']==n
        assert rec['global_steps']==5 and rec['skipped']==0 and not rec['errors']
        assert len(rec['steps'])==5 and all(s['step']==i and not s['errors'] and
                s['removed']==2*len(s['nodes']) and len(s['order'])>0 for i,s in enumerate(rec['steps']))
        for tag,src in [('site','probe/sitecustomize.py'),('observer','probe/sibling_trace.py'),
                        ('checkpoint','overlay/checkpoint_progress.py'),('overlay','overlay/sitecustomize.py'),
                        ('train','workload/train.py')]:
            assert rec['hashes'][tag]==sha256(Path(src).read_bytes()).hexdigest(),tag
        rt=json.loads((root/'runtime.json').read_bytes())
        assert rt["torch"]=="2.10.0+cpu" and rt["torch_npu"]=="2.10.0.post6+git38e483e.hstu5.default1"
        assert rt["deepspeed"]=="0.19.3" and rt["encoder_trainable_parameters"]==2995716096
        assert rt["num_experts"]==32 and rt["top_k"]==5 and rt["checkpoint_layers"]
    print("SIBLING_RUN_OK",n,len(rows))
