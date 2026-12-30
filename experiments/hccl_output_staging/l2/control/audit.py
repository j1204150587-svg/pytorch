"""Independent destroy_event audit for three archived B samples and one J. Read-only inputs."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = (
    ("residue", ("db","dj"), "827b2b8d8756d704a65b069e5c9090826263c7ca66c165d35bf05ddd1ddef78c"),
    ("fence", ("db",), "dbdc8ca2222995961e8c8ec1b7fa6379c28b97ea2076b8d0a3654e9228ede687"),
    ("demand", ("db",), "d9ed97a990789c739cd37b2a7fe3403dbcdefdeba5ecf1238236a2dbbc32b21f"))
EN = "Enqueue@destroy_event"
DE = "Dequeue@destroy_event"
ACL = "AscendCL@aclrtDestroyEvent"
RT = "Runtime@EventDestroy"
QUERY = "AscendCL@aclrtQueryEventStatus"
HOST = "AscendCL@aclrtLaunchKernelWithHostArgs"
LAUNCH = (HOST, "Runtime@KernelLaunchWithHandle", "AscendCL@aclrtMemcpyAsync")
EVENT = ("AscendCL@aclrtRecordEvent", "AscendCL@aclrtStreamWaitEvent")
NAMES = ("jagged_input_and_h2d", "sharded_lookup", "ranking_forward_and_loss",
         "ranking_backward", "optimizer_step")
MOVE = "aclnnInplaceCopy_TensorMoveAiCore_TensorMove"
ORDER = ("residue_db", "residue_dj", "fence_db", "demand_db")


def need(ok, *msg):
    if not ok:
        raise ValueError(msg)


def one(xs, *msg):
    xs = list(xs)
    need(len(xs) == 1, msg, len(xs), xs[:3])
    return xs[0]


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ns(value):
    return round(Decimal(str(value))*1000)


class S(NamedTuple):
    a: int
    b: int
    name: str
    tid: int
    key: int

    def inside(self, p):
        return self.tid == p.tid and p.a <= self.a and self.b <= p.b+1


class Index:
    def __init__(self, spans):
        self.rows = sorted(spans, key=lambda x: x.a)
        self.t = [x.a for x in self.rows]

    def starts(self, a, b):
        return self.rows[bisect_left(self.t,a):bisect_left(self.t,b)]

    def before(self, a):
        i = bisect_left(self.t,a)
        return self.rows[i-1] if i else None


def files(args):
    for study, runs, lock in SOURCES:
        if study == "residue":
            root, archive = args.refs, args.archive
        else:
            folder = getattr(args, study)
            root, archive = folder/"evidence", folder/"traces.tgz"
        content = (root/"traces.sha256").read_bytes()
        need(sha256(content).hexdigest() == lock, study, "trace manifest changed")
        expected = {n:h for h,n in (r.split("  ",1) for r in content.decode().splitlines())
                    if n.endswith("/trace_view.json") and n.split("/")[0] in runs}
        need(len(expected) == 2*len(runs), study)
        with tarfile.open(archive, "r|gz") as tf:
            for m in tf:
                path = m.name.removeprefix("./")
                if path not in expected:
                    continue
                raw = tf.extractfile(m).read()
                h = sha256(raw).hexdigest()
                need(h == expected.pop(path), path)
                run, rank = path.split("/")[:2]
                yield study+"_"+run, 6+int(rank[-1]), path, h, raw
                del raw
                if not expected:
                    break
        need(not expected, expected)


def parse(raw):
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data["traceEvents"]
    ids = {x["pid"]:x["args"]["name"] for x in data if x.get("name") == "process_name"}
    groups, hardware, flow = defaultdict(list), {}, set()
    for x in data:
        phase, cat = x.get("ph"), x.get("cat")
        if phase == "s" and cat == "HostToDevice":
            flow.add((x["tid"], ns(x["ts"])))
        if phase != "X":
            continue
        proc, n = ids[x["pid"]], x["name"]
        v = x.get("args") or {}
        if cat in ("enqueue","dequeue"):
            kind = cat
        elif proc == "CANN":
            kind = "cann"
        elif proc == "Ascend Hardware":
            kind = "hardware"
        elif n.startswith("ProfilerStep#"):
            kind = "steps"
        elif n in NAMES:
            kind = "markers"
        elif n == "destroy_event":
            kind = "cpu"
        elif proc == "Communication" and n.startswith("hcom_"):
            kind = "collective"
        else:
            continue
        a = ns(x["ts"])
        r = S(a, a+ns(x["dur"]), n, x["tid"], v.get("correlation_id",v.get("connection_id",-1)))
        groups[kind].append(r)
        if kind == "hardware":
            hardware[r] = (n, v.get("Task Type"), v.get("size(B)"), v.get("operation"))
    for group in groups.values():
        group.sort(key=lambda x: x.a)
    need(len(groups["hardware"]) == len(hardware), "duplicate physical row")
    return groups, hardware, flow


def backcopies(tag, rows, pops, eq, out):
    """Find J independently of previous queue labels or trace IDs."""
    nodes = {x.key:x for x in rows["cann"] if x.name == "Node@launch"}
    ag = [x for x in rows["collective"] if x.name.startswith("hcom_allGather")]
    copies = [x for x in rows["hardware"] if x.tid == 45 and x.name == MOVE]
    need(len(ag) == 3 and len(copies) == (3 if tag == dict(sample="residue_dj",device=6) else 0),
         tag, "AG / extra copy", len(copies))
    ids, acl = set(), set()
    for i, (a, x) in enumerate(zip(ag, copies)):
        node = nodes[x.key]
        pop = one((p for p in pops.values() if node.inside(p)), "copy pop", tag, i)
        q = eq[pop.key]
        prev = one((p for p in pops.values() if nodes[a.key].inside(p)), "gather pop")
        call = one((z for z in rows["cann"] if z.name == HOST and z.inside(node)), "copy submission")
        need(a.b <= x.a+1 and prev.b <= pop.a and prev.key < pop.key and
             eq[prev.key].name == "Enqueue@HcclAllGather" and q.name == "Enqueue@aclnnInplaceCopy",
             "AG copy sequence", tag, i)
        out["copies"].append(dict(**tag,step=i+4,cid=q.key,ag_cid=prev.key,ag_end_ns=a.b,
            device_start_ns=x.a,device_end_ns=x.b,stream=x.tid,node_conn=x.key,hostargs_conn=call.key))
        ids.add(q.key)
        acl.add(call)
    return ids, acl, set(copies)


def names(seq):
    return [x.name for x in seq]


def process(sample, device, path, h, raw, out):
    tag = dict(sample=sample, device=device)
    rows, hardware, flow = parse(raw)
    queue = sorted(rows["enqueue"], key=lambda x:x.key)
    eq = {x.key:x for x in queue}
    pops = {x.key:x for x in rows["dequeue"]}
    need(len(queue) == len(eq) == len(pops) == len(rows["dequeue"]) and
         eq.keys() == pops.keys() and list(eq) == list(range(min(eq),max(eq)+1)), tag,"queue keys")
    need(all(q.name.replace("Enqueue@", "Dequeue@") == pops[q.key].name for q in queue), tag)
    for order, timed in (("enqueue",rows["enqueue"]), ("dequeue",rows["dequeue"])):
        for i, (expected, item) in enumerate(zip(queue,timed)):
            if expected.key != item.key:
                q = eq[item.key]
                d = pops[q.key]
                out["reorders"].append(dict(**tag,order=order,index=i,expected_cid=expected.key,
                    actual_cid=item.key,name=q.name,producer=q.tid,consumer=d.tid,
                    enqueue_ns=q.a,enqueue_end_ns=q.b,dequeue_ns=d.a,dequeue_end_ns=d.b))
    need(len({p.tid for p in pops.values()}) == 1, "consumer count", tag)
    consumer = next(iter(pops.values())).tid
    steps = rows["steps"]
    need([int(x.name[13:])+1 for x in steps] == [4,5,6], tag)
    main = steps[0].tid
    dropped, drop_acl, drop_hw = backcopies(tag, rows, pops, eq, out)
    apis = Index(x for x in rows["cann"] if x.tid == consumer)
    hw = Index(hardware)
    device_cids = {x.key for x in rows["hardware"]+rows["collective"]}
    queries = defaultdict(list)
    for x in rows["cann"]:
        if x.name == QUERY:
            queries[x.tid].append(x)
    qindex = {tid:Index(xs) for tid,xs in queries.items()}
    non_destroy = [q for q in queue if q.name != EN and q.key not in dropped]
    raw = names(queue)
    corrected = [x.name for x in queue if x.key not in dropped]
    tf = defaultdict(Counter)
    for q in queue:
        tf[q.tid][q.name] += 1
    roles = {tid:("main" if tid == main else "only_destroy" if set(totals) == {EN} else "other_producer")
             for tid,totals in tf.items()}
    pure = {tid for tid in tf if roles[tid] == "only_destroy"}
    counts = Counter()
    cells, cells_all = defaultdict(list), defaultdict(list)
    top = next(i for i,q in enumerate(non_destroy) if q.name == "Enqueue@aclnnLtScalar")
    tail = max(i for i,q in enumerate(non_destroy) if q.name == "Enqueue@HcclAllGather")
    pos = 0
    seen = set()
    by_key = {q.key:i for i,q in enumerate(rows["dequeue"])}
    for i, q in enumerate(queue):
        if q.key in dropped:
            continue
        if q.name != EN:
            pos += 1
            continue
        pop = pops[q.key]
        nested = apis.starts(pop.a,pop.b)
        wrapper = one((x for x in nested if x.name == ACL),tag,q.key,ACL)
        runtime = one((x for x in nested if x.name == RT),tag,q.key,RT)
        need(pop.name == DE and wrapper.inside(pop) and runtime.inside(wrapper), tag, q.key, "nesting")
        linked = [x for x in nested if x.key in device_cids or (x.tid,x.a) in flow]
        need(not linked and not any(x.name in LAUNCH+EVENT or x.name=="Node@launch" for x in nested),
             tag, q.key, "hardware or submission inside destroy", linked)
        need(not seen.intersection({wrapper,runtime}), tag, "duplicate destroy pairing")
        seen.update([wrapper,runtime])
        cpu = [x for x in rows["cpu"] if q.inside(x)]
        need(len(cpu) <= 1, "overlapping CPU destroy annotations")
        before = qindex[q.tid].before(q.a) if q.tid in qindex else None
        step = one((i+4 for i,w in enumerate(steps) if w.a<=q.a<w.b), tag, q.key, "outside profiler step")
        phase = next((x.name for x in rows["markers"] if x.a <= q.a < x.b),"other")
        zone = "head" if pos<=top else "tail" if pos>tail else "inside"
        counts[zone] += 1
        prev = non_destroy[pos-1] if pos else None
        after = non_destroy[pos] if pos < len(non_destroy) else None
        cells_all[pos].append(q.key)
        if q.tid in pure:
            cells[pos].append(q.key)
        di = by_key[q.key]
        row = dict(**tag,step=step,zone=zone,phase=phase,slot=pos,index=i,cid=q.key,
            pop_index=di,prev_pop=rows["dequeue"][di-1].name if di else "",
            next_pop=rows["dequeue"][di+1].name if di+1<len(queue) else "",
            producer=q.tid,role=roles[q.tid],consumer=pop.tid,cpu_annotation=bool(cpu),
            prev_cid=queue[i-1].key if i else "",prev=queue[i-1].name if i else "",
            next_cid=queue[i+1].key if i+1<len(queue) else "",next=queue[i+1].name if i+1<len(queue) else "",
            stable_prev=prev.name if prev else "",stable_next=after.name if after else "",
            query_end_ns=before.b if before else "",query_to_enqueue_us=(q.a-before.b)/1e3 if before else "",
            step_offset_us=(q.a-steps[step-4].a)/1e3,enqueue_ns=q.a,enqueue_end_ns=q.b,
            dequeue_ns=pop.a,dequeue_end_ns=pop.b,acl_conn=wrapper.key,acl_ns=wrapper.a,acl_end_ns=wrapper.b,
            runtime_conn=runtime.key,runtime_ns=runtime.a,runtime_end_ns=runtime.b,
            enqueue_us=(q.b-q.a)/1e3,queue_wait_us=max(0,pop.a-q.b)/1e3,service_us=(pop.b-pop.a)/1e3,
            acl_us=(wrapper.b-wrapper.a)/1e3,runtime_us=(runtime.b-runtime.a)/1e3,
            nested="|".join(names(nested)),linked_hw=len(linked),coincident_hw_starts=len(hw.starts(pop.a,pop.b)))
        out["destroy"].append(row)
    need(seen == {x for x in rows["cann"] if x.name in (ACL,RT)},tag,"unpaired destroy API")
    for tid,counts_for_tid in sorted(tf.items()):
        if not counts_for_tid[EN]:
            continue
        items = [x for x in out["destroy"] if x["sample"]==sample and x["device"]==device and x["producer"]==tid]
        out["threads"].append(dict(**tag,tid=tid,role=roles[tid],enqueues=sum(counts_for_tid.values()),
            destroy=counts_for_tid[EN],queries=len(queries[tid]),head=sum(x["zone"]=="head" for x in items),
            inside=sum(x["zone"]=="inside" for x in items),tail=sum(x["zone"]=="tail" for x in items),
            cpu_annotations=sum(x["cpu_annotation"] for x in items),
            other_calls="|".join(sorted(set(x.name for x in rows["cann"] if x.tid == tid and x.name!=QUERY)))
                if tid in pure else "", service_us=round(sum(x["service_us"] for x in items),3)))
    for pos in [*range(12),*range(len(queue)-16,len(queue))]:
        q = queue[pos]
        pop = pops[q.key]
        out["edges"].append(dict(**tag,index=pos,cid=q.key,name=q.name,producer=q.tid,consumer=pop.tid,
             enqueue_ns=q.a,dequeue_ns=pop.a,from_start_us=(q.a-steps[0].a)/1e3,
             to_end_us=(steps[-1].b-q.a)/1e3))
    def physical(drop):
        by_stream = defaultdict(list)
        for x in rows["hardware"]:
            if x not in drop:
                by_stream[x.tid].append(hardware[x])
        return [(k,digest(v)) for k,v in sorted(by_stream.items())]
    sets = dict(raw=raw, no_destroy=[n for n in raw if n!=EN], no_copy=corrected, both=names(non_destroy),
                no_copy_main_workers=[q.name for q in queue if q.key not in dropped and q.tid not in pure],
                raw_enqueue_time=names(rows["enqueue"]),
                no_destroy_enqueue_time=[q.name for q in rows["enqueue"] if q.name!=EN],
                both_enqueue_time=[q.name for q in rows["enqueue"] if q.name!=EN and q.key not in dropped],
                raw_dequeue=names(rows["dequeue"]),
                no_destroy_dequeue=[p.name for p in rows["dequeue"] if p.name!=DE],
                stable_workers_dequeue=[p.name for p in rows["dequeue"] if p.key not in dropped and eq[p.key].tid not in pure],
                both_dequeue=[p.name for p in rows["dequeue"] if p.name!=DE and p.key not in dropped],
                acl_raw=[x.name for x in rows["cann"] if x.name in LAUNCH],
                acl_no_copy=[x.name for x in rows["cann"] if x.name in LAUNCH and x not in drop_acl],
                event_api=[x.name for x in rows["cann"] if x.name in EVENT],
                physical_raw=physical(set()),physical_no_copy=physical(drop_hw))
    out["summary"].append(dict(**tag,file=path,sha256=h,first_cid=min(eq),last_cid=max(eq),
        queue=len(queue),destroy=raw.count(EN),head=counts["head"],inside=counts["inside"],tail=counts["tail"],
        first_model_slot=top,last_ag_slot=tail,step4_start_ns=steps[0].a,step6_end_ns=steps[-1].b,
        consumer=consumer,cpu_attrs=len(rows["cpu"]),only_destroy=sum(tf[tid][EN] for tid in pure),
        copied=len(dropped),acl_destroy=len(seen)//2,physical=len(hardware),
        **{k+"_sha":digest(v) for k,v in sets.items()}))
    need(sets["both"] == sets["both_enqueue_time"] ==
         [n.replace("Dequeue@","Enqueue@") for n in sets["both_dequeue"]], tag, "schedule projection")
    return sets,cells_all,cells,top,tail


def compare(left,right,d,records,out):
    a, x, xp, first, last = records[left,d]
    b, y, yp, first2, last2 = records[right,d]
    pair = dict(control=left,comparison=right,device=d)
    need((first,last)==(first2,last2),pair,"boundary mismatch")
    checks = {"same_"+k:v==b[k] for k,v in a.items()}
    need(all(checks["same_"+k] for k in ("both","both_enqueue_time","no_copy_main_workers",
         "stable_workers_dequeue","both_dequeue","physical_no_copy","acl_no_copy","event_api")),
         pair, checks)
    zones = Counter()
    n=0
    for i in sorted(set(x) | set(y)):
        before,after = x.get(i,[]),y.get(i,[])
        l,r = xp.get(i,[]),yp.get(i,[])
        need(len(before)-len(l) == len(after)-len(r),pair,i,"ordinary producer destroy displacement")
        if len(before)==len(after):
            continue
        zone = "head" if i<=first else "tail" if i>last else "inside"
        zones[zone]+=len(after)-len(before)
        n+=1
        out["differences"].append(dict(**pair,zone=zone,slot=i,prior=a["both"][i-1] if i else "",
            after=a["both"][i] if i<len(a["both"]) else "",signed_difference=len(after)-len(before),
            left_count=len(before),right_count=len(after),left_ids="|".join(map(str,before)),
            right_ids="|".join(map(str,after)),left_only_destroy_ids="|".join(map(str,l)),
            right_only_destroy_ids="|".join(map(str,r))))
    need(sum(zones.values()) == b["raw"].count(EN)-a["raw"].count(EN), pair,"destroy count")
    out["comparison"].append(dict(**pair,raw_delta=len(b["raw"])-len(a["raw"]),
        destroy_delta=sum(zones.values()),head=zones["head"],inside=zones["inside"],tail=zones["tail"],
        different_slots=n,**checks))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--refs",type=Path,default=ROOT/"refs")
    cli.add_argument("--archive",type=Path,default=ROOT/"preview.tgz")
    for name in ("fence","demand"):
        cli.add_argument("--"+name,type=Path,default=ROOT.parent/("Qwen3-MoE-Infra67-"+name))
    cli.add_argument("--check",action="store_true",help="byte-compare existing small tables")
    args = cli.parse_args()
    records,out = {},defaultdict(list)
    for sample,d,path,h,raw in files(args):
        records[sample,d] = process(sample,d,path,h,raw,out)
        print(sample,d,len(records[sample,d][0]["raw"]), "queue records",flush=True)
        del raw
    need(len(records)==8,"missing traces")
    for i,left in enumerate(ORDER):
        for right in ORDER[i+1:]:
            for d in (6,7):
                compare(left,right,d,records,out)
    for name,rows in out.items():
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        payload=f.getvalue().encode("utf-8")
        path=HERE/(name+".csv")
        if args.check:
            need(path.read_bytes()==payload,"nonreproducible table",path)
        else:
            path.write_bytes(payload)
        print(name,len(rows),sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
