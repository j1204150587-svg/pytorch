"""Supplemental classification only. Keeps the strict audit failure."""
from pathlib import Path
import analyze as main
import sys
from hashlib import sha256
import types
import json

original = main.tool

def extended(folder, name):
    mod = original(folder, name)
    if name != "control/audit.py":
        return mod
    path = folder/name
    text = path.read_text(encoding='utf-8')
    guard = '    need(seen == {x for x in rows["cann"] if x.name in (ACL,RT)},tag,"unpaired destroy API")'
    if text.count(guard)!=1:
        raise ValueError("wrong destroy check")
    source = text.replace(guard,'''    extra = {x for x in rows["cann"] if x.name in (ACL,RT)} - seen
    for x in sorted(extra):
        need(x.name==RT and x.tid==consumer and x.key not in device_cids and (x.tid,x.a) not in flow
             and x.b < min(steps[0].a,rows["dequeue"][0].a,rows["enqueue"][0].a),
             "unexplained destroy API",tag,x)
        out["unpaired"].append(dict(**tag,tid=x.tid,api=x.name,start_ns=x.a,end_ns=x.b,
            conn=x.key,step4_start_ns=steps[0].a,first_enqueue_ns=rows["enqueue"][0].a,
            first_dequeue_ns=rows["dequeue"][0].a,linked=False))
    need(seen | extra == {x for x in rows["cann"] if x.name in (ACL,RT)}, tag)''')
    exec(compile(source,str(path),'exec'),mod.__dict__)
    return mod

def save(rows, summary, folder, check):
    if not rows["unpaired"]:
        raise ValueError("expected an unmatched destroy")
    summary['supplementary_only']=True
    summary['paired_subsets_consistent']=summary['structural_pass']
    summary['structural_pass']=False
    summary['c10d_screen_pass']=False
    summary['device_both_endpoints_7_6ms']=False
    summary['errors'].append("strict failure: unpaired pre-window Runtime@EventDestroy, see unpaired.csv")
    original_save(rows, summary, folder, check)

if __name__=='__main__':
    original_save = main.write
    main.tool=extended
    main.write=save
    main.main()
