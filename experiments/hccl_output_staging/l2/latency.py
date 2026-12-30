"""Extract producer/queue/consumer/ACL latency from verified paired Level2 exports."""
import argparse
from collections import defaultdict
import csv
import json
from math import ceil
from pathlib import Path
from statistics import mean
from compare import input_data, NEED, ns, ACL

def grouped(rows, arm, device, source, label, values, steps):
    a=sorted(float(v) for v in values)
    if not a:return
    def q(p):return a[ceil(len(a)*p)-1]
    rows.append(dict(arm=arm,device=device,source=source,metric=label,n=len(a),steps=steps,per_step=len(a)/steps,
                     mean=mean(a),p50=q(.50),p95=q(.95),p99=q(.99),maximum=a[-1],minimum=a[0]))

def process(data, out, tag):
    ev=json.loads(data)
    if isinstance(ev,dict):ev=ev["traceEvents"]
    enq,deq,ops={}, {},defaultdict(list)
    values=out[tag]
    for event in ev:
        if event.get("ph")!="X":continue
        name=event["name"]
        cat=event.get("cat")
        args=event.get("args",{})
        tid=event["tid"]
        if cat in ("enqueue","dequeue"):
            dest=enq if cat=="enqueue" else deq
            n=int(args["correlation_id"])
            assert n not in dest
            dest[n]=(name,ns(event["ts"]),ns(event["dur"]),tid)
        elif cat=='cpu_op' and name.startswith('aten::'):
            ops[tid].append((ns(event["ts"]),ns(event["dur"])))
        elif name in ACL or "GetWorkspaceSize" in name:
            metric="workspace_us" if "GetWorkspaceSize" in name else name+"_us"
            values['all',metric].append(ns(event["dur"])/1e3)
    assert set(enq)==set(deq)
    # A nearest enclosing ATen span is only an upper envelope of argument preparation.
    items=defaultdict(list)
    for k,(name,t,d,tid) in enq.items():
        other,td,dd,_=deq[k]
        assert name.replace("Enqueue@","Dequeue@")==other
        for label,v in [('enqueue_us',d),('wait_us',td-t-d),('consumer_us',dd)]:
            values['all',label].append(v/1e3)
        if not name.endswith('_event'):
            items[tid].append((t,d))
    for tid,group in items.items():
        spans=sorted(ops[tid])
        i=0
        active=[]
        for t,d in sorted(group):
            while i<len(spans) and spans[i][0]<=t:
                a,b=spans[i]
                active.append((a,a+b))
                i+=1
            active=[x for x in active if x[1]>=t]
            parents=[x for x in active if x[1]+1>=t+d]
            if parents:
                values['matched_aten','start_to_enqueue_us'].append((t-parents[-1][0])/1e3)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("evidence"))
    p.add_argument("--archive",type=Path,default=Path("traces.tgz"))
    p.add_argument("--summary",type=Path,default=Path("l2/replay"))
    p.add_argument("--out",type=Path,default=Path("l2/latency.csv"))
    args=p.parse_args()
    with (args.summary/"j_links.csv").open(newline='') as f:
        links=list(csv.DictReader(f))
    runs=sorted({r['run'] for r in links})
    out=defaultdict(lambda:defaultdict(list))
    for r in links:
        for m in ['enqueue_us','wait_us','service_us','node_us','launch_lead_ms','device_ms']:
            out[r['run'][-1],int(r['device'])][r['role'],m].append(float(r[m]))
    with (args.summary/"j_windows.csv").open(newline='') as f:
        for r in csv.DictReader(f):
            for m in ['c10d_us','copyback_hostargs_us']:
                if r[m]:out[r['run'][-1],int(r['device'])]['allgather',m].append(float(r[m]))
    inputs=[]
    for run,device,data in input_data(args.root,args.archive,runs,inputs):
        print("parse",run,device,flush=True)
        process(data[NEED[0]],out,(run[-1],device))
    assert all(r['verified'] for r in inputs)
    rows=[]
    for (arm,device),group in sorted(out.items()):
        steps=3*sum(n[-1]==arm for n in runs)
        for (source,metric),vals in sorted(group.items()):
            grouped(rows,arm,device,source,metric,vals,steps)
    with args.out.open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    print("verified",len(inputs),"raw inputs",len(rows),"distributions")

if __name__=="__main__":main()
