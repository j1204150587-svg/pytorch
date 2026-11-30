"""Join microprobe markers to enqueue/dequeue, ACL APIs and physical submissions using flow IDs."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
from decimal import Decimal
import gzip
import json
from pathlib import Path


def ns(x):
    return int(Decimal(str(x))*1000)


def analyze(trace):
    opener=gzip.open if trace.suffix==".gz" else open
    with opener(trace,"rt",encoding="utf-8-sig") as f:doc=json.load(f)
    events=doc if isinstance(doc,list) else doc["traceEvents"]
    pid={e["args"]["name"]:e["pid"] for e in events if e["name"]=="process_name"}
    marks={}; enqueue=[]; dequeue=defaultdict(list); sources={}; targets={}
    physical={}; apis=defaultdict(list)
    for e in events:
        phase,name=e["ph"],e["name"]; cat=e.get("cat");tid=e["tid"]
        if cat=="HostToDevice" and phase in ("s","f"):
            bucket=sources if phase=="s" else targets
            assert e["id"] not in bucket
            bucket[e["id"]]=(tid,ns(e["ts"]))
        if phase!="X":continue
        s=ns(e["ts"]); end=s+ns(e["dur"]); a=e.get("args",{})
        if name.startswith("D910_"):marks[name]=(tid,s,end)
        elif cat=="enqueue":enqueue.append((tid,s,end,a["correlation_id"],name))
        elif cat=="dequeue":dequeue[tid].append((s,end,a["correlation_id"]))
        elif e["pid"]==pid["CANN"] and name.startswith(("AscendCL@aclrtLaunchKernel","AscendCL@aclrtMemcpy")):
            apis[tid].append((s,end,name))
        elif e["pid"]==pid["Ascend Hardware"] and "Task Id" in a:
            physical[tid,s]=(a["Task Type"],a["Physic Stream Id"],a["Task Id"],name)
    queue={};result={}
    for name,(tid,lo,hi) in marks.items():
        q={qid:op for tid2,s,e,qid,op in enqueue if tid==tid2 and lo<=s and e<=hi and "aclnn" in op}
        assert len(q)==8,(name,q)
        result[name]=dict(requests=q,api=Counter(),physical=Counter(),streams=Counter())
        for qid in q:
            assert qid not in queue
            queue[qid]=name
    assert len(marks)==8
    for tid,items in dequeue.items():
        items.sort()
        starts=[s for s,e,qid in items]
        def owner_at(t,end):
            i=bisect_right(starts,t)-1
            return items[i][2] if i>=0 and end<=items[i][1] else None
        for s,e,name in apis[tid]:
            qid=owner_at(s,e)
            if qid in queue:result[queue[qid]]["api"][name]+=1
        for flow,(src_tid,s) in sources.items():
            if src_tid!=tid:continue
            qid=owner_at(s,s)
            if qid not in queue:continue
            task=physical.get(targets[flow])
            if task is None:continue
            kind,stream,task_id,name=task
            if kind not in ("AI_CORE","MIX_AIV","AI_VECTOR_CORE","SDMA_SQE"):continue
            row=result[queue[qid]]
            row["physical"][name]+=1;row["streams"][stream]+=1
    for name,row in result.items():
        calls=sum(row["api"].values());tasks=sum(row["physical"].values())
        assert calls==tasks and tasks>0 and len(row["streams"])==1,(name,row)
        row["launches_per_request"]=calls/len(row["requests"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(analyze(args.trace),indent=2)+"\n")
