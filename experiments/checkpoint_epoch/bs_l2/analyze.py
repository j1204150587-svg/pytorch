"""Run the unmodified B/S tests on the independent corrected build, with c-prefixed IDs."""
from hashlib import sha256
from pathlib import Path
from types import ModuleType
import re, sys
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
root=here.parents[1]/'Qwen3-MoE-Infra67-scratch'/'l2'
pins={
    "ingest": "aa791efc88cbed2b1933d58d753e9fe4432d22aeeb24184f072d6e218be13ae1",
    "windows": "8c9e4de69881d09aa1afe6f4b8a92b2a78e23c00d842fbda07b8512a74248a12",
    "review": "504942fa33323e39c65d8fe7e90164ce1d8ee4d7b6b2939cde0930707668f695",
    "costs": "2c814c6bd063acb6ba43a883ab780d405bc5be041ad6e5268cd6dadeed055d30",
    "analyze": "bd24115950d8637359f4bd878ee20f27b32bb81967d1a7837d4c9a1b5781a087",
}
if '--self-test' in sys.argv: raise ValueError('Use original for historical tests')
for n,h in pins.items():
    p=root/(n+'.py')
    b=p.read_bytes()
    if sha256(b).hexdigest()!=h:raise ValueError(p)
    code=re.sub(r'"(d2?[bs])"',r'"c\1"',b.decode())
    mod=sys.modules[n]=ModuleType(n)
    mod.__file__=str(p)
    exec(compile(code,str(p),'exec'),mod.__dict__)
assert sys.modules['ingest'].RUNS==('cdb','cds','cd2s','cd2b')
sys.argv[1:1]=['--archive',str(here/'preview.tgz'),'--manifest',str(here/'inputs.sha256'),'--out',str(here/'replay')]
mod.main()
