"""Cross-architecture audit of nonzero relative L2 errors after unpack_verified.py.
The authoritative byte checks are performed separately on the original aarch64 host.
"""
import argparse
import csv
from decimal import Decimal as D, localcontext
from pathlib import Path
import json
import hashlib
import io
import math
import numpy as np

root=Path(__file__).resolve().parent
ev=root/"evidence"

def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def norm(arr):
    return sum(D.from_float(float(v))**2 for v in arr.ravel()).sqrt()


def recompute():
    hashes={k:h for h,k in (line.split("  ",1) for line in (ev/'results.sha256').read_text(encoding="utf8").splitlines())}
    def read(name):
        b=(ev/name).read_bytes()
        check(hashlib.sha256(b).hexdigest()==hashes[name],name)
        return b
    original=json.loads(read('audit_scratch.json'))
    rows=[]
    count=0
    for name,pair in original['numeric'].items():
        x,y=name.split('-')
        for rank,r in pair.items():
            def npz(run):
                return np.load(io.BytesIO(read(f'{run}/rank00{rank}/samples.npz')),allow_pickle=False)
            with npz(x) as first,npz(y) as second:
                check(len(first.files)==32 and set(first.files)==set(second.files)==set(r['detail']),name)
                for key,rec in r['detail'].items():
                    a,b=[s[key].astype(np.float64) for s in (first,second)]
                    check(a.shape==b.shape and a.size==rec['n'] and np.isfinite(a).all() and np.isfinite(b).all(),key)
                    diff=a-b
                    check(float(np.abs(diff).max())==rec['max_abs'],key)
                    count+=1
                    actual=rec["rel_l2"]
                    if not diff.any():
                        check(actual==0,key)
                        continue
                    with localcontext() as ctx:
                        ctx.prec=100
                        reference=norm(diff)/max(norm(a),D('1e-20'))
                        ulps=abs(D.from_float(actual)-reference)/D.from_float(math.ulp(actual))
                        check(reference<=D('0.01' if key.startswith('logits_') else '0.03'),key)
                        rows.append(dict(pair=name,device=6+int(rank),key=key,arm_rel_l2=actual,
                            decimal_100=str(reference),absolute_diff=str(abs(D.from_float(actual)-reference)),
                            ulps=str(ulps)))
    check(count==384,count)
    print('DECIMAL_CHECK_OK',count,'arrays',len(rows),'nonzero','max ulps',max(float(r['ulps']) for r in rows))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    opts=p.parse_args()
    data=recompute()
    buf=io.StringIO()
    wr=csv.DictWriter(buf,fieldnames=data[0].keys(),lineterminator='\n')
    wr.writeheader()
    wr.writerows(data)
    path=root/'decimal_check.csv'
    if opts.check or path.exists():
        check(path.read_bytes()==buf.getvalue().encode(),'replay changed')
    else:
        with path.open('xb') as f:
            f.write(buf.getvalue().encode())
