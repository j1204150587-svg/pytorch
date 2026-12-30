"""Audit the first two chunks, event enqueue changes and service tails."""
import csv
from collections import Counter
from pathlib import Path
import io
import math
import sys
from statistics import mean
import compare as c

root, archive, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trace_stats import events

def read(name):
    with (out / name).open(encoding='utf8', newline='') as src:
        return list(csv.DictReader(src))

parts = read('segments.csv')
counts, tails, splits = [], [], []
for row in read('fence_steps.csv'):
    arm, device, step = row['run'], int(row['device']), row['step']
    pieces = [p for p in parts if p['run']==arm and p['step']==step]
    assert [int(p['chunk']) for p in pieces]==list(range(1,30))
    assert all(int(p['connection'+str(device-6)]) == int(row['ag_conn']) for p in pieces)
    third = int(pieces[2]['local'+str(device-6)+'_ns'])
    prefix = (third - int(row['ag_ns'])) / 1e6
    assert 0 < prefix < float(row['ag_ms'])
    splits.append(dict(run=arm, device=device, step=step, to_chunk3_ms=prefix,
                       from_chunk3_ms=float(row['ag_ms'])-prefix,
                       third_minus_write_end_ms=(third-int(row['w2_ns']))/1e6-float(row['w2_ms']),
                       complete_ms=row['start_to_completion_ms'], fenced_ms=row['start_to_fenced_ms']))
c.save(out/'split.csv', splits)
for (run, rank, filename), raw, entry in c.files(root, archive, ['db','df']):
    if filename!='trace_view.json':
        continue
    tag = dict(run=run, device=c.RANKS.index(rank)+6)
    ev = Counter()
    q, d, api = {}, {}, {}
    for e in events(io.TextIOWrapper(io.BytesIO(raw), encoding='utf-8-sig')):
        if e.get('ph')!='X':
            continue
        cat, name = e.get('cat'), e.get('name','')
        if cat in ('enqueue','dequeue'):
            n = int(e['args']['correlation_id'])
            data = q if cat=='enqueue' else d
            assert n not in data
            data[n] = (name, c.ns(e['ts']), c.ns(e['dur']))
            if cat=='enqueue' and name.endswith('_event'):
                ev[name]+=1
        elif name in c.LAUNCH:
            api.setdefault(name,[]).append(c.ns(e['dur']))
    print(tag, ev, len(q),len(d), flush=True)
    counts.append(dict(**tag, **dict(sorted(ev.items()))))
    def record(kind, metric, numbers):
        a=sorted(numbers)
        def quant(p):
            return a[math.ceil(p*len(a))-1]/1e3
        tails.append(dict(**tag, kind=kind, metric=metric, n=len(a), per_step=len(a)/3,
                          mean_us=mean(a)/1e3, p50_us=quant(.5), p95_us=quant(.95),
                          p99_us=quant(.99), max_us=quant(1)))
    for name in c.LAUNCH:
        record(name,'api',api[name])
    for kind in (c.AG,'Enqueue@aclnnInplaceZero','non_event'):
        ids=[n for n,x in q.items() if (not x[0].endswith('_event') if kind=='non_event' else x[0]==kind)]
        paired=[n for n in ids if n in d]
        record(kind,'enqueue',(q[n][2] for n in ids))
        record(kind,'queue_wait',(d[n][1]-q[n][1]-q[n][2] for n in paired))
        record(kind,'dequeue',(d[n][2] for n in paired))
c.save(out/'events_by_name.csv',counts)
c.save(out/'timings.csv',tails)
