"""Compare two independently launched smoke runs with audit enabled."""
import re, json, sys
from pathlib import Path
from statistics import median
data=[]
for i,directory in enumerate(sys.argv[1:]):
    root=Path(directory)
    log=Path(directory+'.log').read_text(errors='replace')
    hashes=re.findall(r'([a-f0-9]{64})  addr_pkg/torch_npu/lib/libtorch_npu.so',log)
    if not hashes:
        hashes=re.findall(r'(?<!\w)([a-f0-9]{64})(?!\w)',log)
    assert hashes and len(set(hashes))==1
    hits=re.findall(r'NPU_STAGE_HIT device=(\d+) bytes=(\d+) mod512=(\d+) free=(\d+) slot=(-?\d+)',log)
    assert len(hits)==13*i==log.count('NPU_STAGE_HIT'),hits
    assert sum(int(h[1])==3009491280 for h in hits)==7*i
    for rank in range(2):
        v=[json.loads(line) for line in (root/f'smoke{rank}.jsonl').read_text().splitlines()]
        assert [e['case'] for e in v]==['aligned','partial_alignment','below_limit','other_stream','small','async','frozen_grad','independent','payload','alltoall']
        assert len([h for h in hits if int(h[0])==rank and h[4]=='-1'])==i
        assert len([h for h in hits if int(h[0])==rank and h[4]!='-1'])==(1+9*rank)*i
        assert all(e['rank']==rank for e in v)
        print(root,rank,'isolated payload ms',median(v[-2]['ns'][1:])/1e6)
    data.append(hashes[0])
assert len(data)==2 and len(set(data))==1
