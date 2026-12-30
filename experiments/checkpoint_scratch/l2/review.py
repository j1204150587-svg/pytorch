"""Compare actual submissions, physical tasks, communication and step timing."""
from collections import Counter, defaultdict
from ingest import (EVENT, FILES, LAUNCH, MAIN, PROFILE, RECORD, STEPS, WAIT, Trace, csvrows,
                    digest, ns, one, packed, require, union)
from windows import REPLAY, inspect_frames, mark, append_link

N = 1_504_745_640
MOVE = "aclnnInplaceCopy_TensorMoveAiCore_TensorMove"
EXPECTED_COMM = ["hcom_allReduce"]+["hcom_alltoall","hcom_alltoallv","hcom_alltoallv",
                 "hcom_alltoallv","hcom_allReduce","hcom_allGather"]*3


def submissions(t, tag, out):
    q = t.queue
    names = [s.n for s in t.non_event]
    service = [s.n.replace("Dequeue@","Enqueue@") for s in t.b["dequeue"] if not s.n.endswith("_event")]
    mark(out,tag,"non-event queue vs service",digest(service),digest(names))
    acl = [a.n for a in t.b["api"] if a.n in LAUNCH]
    full_acl = [(t.ordinal[t.parents[a.key]],a.n) for a in t.b["api"] if a.n not in (RECORD,WAIT)]
    by_stream, by_step = defaultdict(list), defaultdict(Counter)
    visible = {}
    non_compute = defaultdict(list)
    for x in t.b["hw"]:
        h = t.hw[x]
        by_stream[x.sid].append(h)
        if h[1] in PROFILE:
            continue
        parent = t.parents[x.key]
        step = t.source[parent]
        if x.n in EVENT:
            require(x.key not in visible,"duplicate physical event",x)
            visible[x.key] = x
            continue
        if not h[1].startswith(("AI_","MIX_","KERNEL")):
            non_compute[x.sid].append((t.ordinal[parent],h))
        by_step[step]["non_event_device"] += 1
    physical = {}
    for sid, seq in sorted(by_stream.items()):
        physical[sid] = digest(seq)
        counts = Counter(h[1] for h in seq)
        out["physical"].append(dict(**tag,stream=sid,count=len(seq),waits=counts["EVENT_WAIT"],
            records=counts["EVENT_RECORD"],type_counts=packed(counts),raw_sha=digest(seq),
            without_events_sha=digest([h for h in seq if h[1] not in EVENT])))
    for item in q:
        c = by_step[t.source[item.key]]
        c["enqueue"] += 1
        if item.n.endswith("_event"):
            c[item.n] += 1
        else:
            c["non_event"] += 1
    events = []
    for api in t.b["api"]:
        cid = t.parents[api.key]
        step = t.source[cid]
        by_step[step][api.n] += 1
        if api.n not in (RECORD,WAIT):
            continue
        hw = visible.get(api.key)
        event = "EVENT_WAIT" if api.n == WAIT else "EVENT_RECORD"
        require(t.eq[cid].n == EVENT[event][1],"wrong event API",api)
        if hw:
            by_step[step][event] += 1
        events.append((step,t.ordinal[cid],event,hw.sid if hw else -1))
    for step in STEPS:
        c = by_step[step]
        part = dict(**tag,step=step)
        for x,y in ((RECORD,"Enqueue@record_event"),(WAIT,"Enqueue@wait_event"),(RECORD,"EVENT_RECORD")):
            mark(out,part,x+" vs "+y,c[x],c[y])
        by_sid = Counter((x.sid,x.n) for x in t.by_step[step] if x.n in EVENT)
        out["counts"].append(dict(**part,enqueue=c["enqueue"],non_event=c["non_event"],
            destroy=c["Enqueue@destroy_event"],record_api=c[RECORD],wait_api=c[WAIT],
            event_record=c["EVENT_RECORD"],event_wait=c["EVENT_WAIT"],
            waits_without_visible_task=c[WAIT]-c["EVENT_WAIT"],hostargs=c[LAUNCH[0]],
            handle=c[LAUNCH[1]],copies=c[LAUNCH[2]],nodes=c["Node@launch"],
            physical_without_profile=len(t.by_step[step]),physical_without_events_or_profile=c["non_event_device"],
            stream_events=packed([(s,n,v) for (s,n),v in sorted(by_sid.items())])))
    # Attach the visible event to the non-event ordinal, not an absolute cross-process task ID.
    comm = [t.comm[x] for x in t.b["comm"]]
    ctask = defaultdict(list)
    for x in t.b["ctask"]:
        ctask[x.sid].append(t.ctask[x])
    mark(out,tag,"collective schedule",[x[0] for x in comm],EXPECTED_COMM)
    for i,x in enumerate(t.b["comm"]):
        sig = t.comm[x]
        item,pop,api = t.link(x)
        mark(out,tag,f"collective {i} rank / algorithm / retry",sig[3:],(2,"RING-RING-NHR","no","no"))
        out["communication"].append(dict(**tag,index=i,step=t.source[item.key],name=sig[0],
            dtype=sig[1],elements=sig[2],ranks=sig[3],algorithm=sig[4],relay=sig[5],retry=sig[6],
            cid=item.key,slot=t.ordinal[item.key],queue=item.n,connection=x.key,start_ns=x.a,end_ns=x.b,
            duration_ms=x.dt/1e6,service_ms=pop.dt/1e6,lead_ms=(x.a-api.b)/1e6))
    counts = Counter(a.n for a in t.b["api"])
    rank = tag["device"]-6
    mark(out,tag,"3-step submission counts",(len(names),*[counts[k] for k in LAUNCH]),
         (33944+3*rank,37804+3*rank,3,2160-rank))
    row = dict(**tag,enqueue=len(q),non_event=len(names),op_sha=digest(names),
        hostargs=counts[LAUNCH[0]],handle=counts[LAUNCH[1]],copies=counts[LAUNCH[2]],acl_sha=digest(acl),
        comm=len(comm),comm_sha=digest([x[:5] for x in comm]),event_wait=sum(x.n=="EVENT_WAIT" for x in t.events),
        event_record=sum(x.n=="EVENT_RECORD" for x in t.events),destroy=sum(x.n=="Enqueue@destroy_event" for x in q),
        wait_api=counts[WAIT],record_api=counts[RECORD],physical=len(t.hw),
        raw_queue_sha=digest([x.n for x in q]),event_sha=digest(events),extended_acl_sha=digest(full_acl),
        communication_tasks_sha=digest(ctask),physical_sha=digest(physical))
    seq = dict(queue=names,service=service,acl=acl,extended_acl=full_acl,comm=comm,
        comm_tasks=sorted((s,digest(v)) for s,v in ctask.items()),
        noncompute=sorted((s,digest(v)) for s,v in non_compute.items()),
        physical=sorted(physical.items()),event_slots=events,raw_queue=[x.n for x in q],
        aten=[x.n for x in t.b["aten"]])
    return row,seq


def staging(t, tag, meta, main, ag, out):
    i = one((i for i,x in enumerate(main) if x.n=="ApplyAdamW1"),tag,"AdamW marker")
    cast = main[i+1]
    moves = [x for x,m in meta.items() if x.n == MOVE and m[4]==m[7]==f'"{N}"' and
             m[5]==m[8]=="DT_BF16" and m[6]==m[9]=="ND"]
    expected = tag["device"]-6
    mark(out,tag,"input staging count",len(moves),expected)
    move = moves[0] if moves else None
    first = main[i+2+expected]
    q = t.link(ag)[0]
    idx = t.ordinal[q.key]
    scopes = [s for s in t.b["c10d::_allgather_base_"] if s.inside(t.cpu[tag["step"]-4])]
    if mark(out,tag,"one c10d scope",len(scopes),1):
        scope = scopes[0]
        mark(out,tag,"AllGather queue inside c10d",q.n=="Enqueue@HcclAllGather" and q.inside(scope),True)
        copy_ops = [s for s in t.b["aten"] if s.n=="aten::copy_" and s.inside(scope)]
        mark(out,tag,"c10d copy count",len(copy_ops),expected)
        if move and copy_ops:
            mark(out,tag,"copy queue inside c10d copy",t.link(move)[0].inside(copy_ops[0]),True)
    returns = [x for x in t.between(ag,first) if x.sid==MAIN and x.n=="EVENT_WAIT"]
    if mark(out,tag,"AllGather return wait",len(returns),1):
        mark(out,tag,"AllGather completed before first zero",ag.b-1<=returns[0].b<=first.a+1,True)
    mark(out,tag,"AG input copy edge",t.non_event[idx-1].n=="Enqueue@aclnnInplaceCopy" and
         t.parents[cast.key] != t.non_event[idx-1].key,bool(expected))
    mark(out,tag,"AG signature",t.comm[ag][:3],("hcom_allGather","BFP16",N))
    mark(out,tag,"AG placement",meta[cast][1]=="Cast" and cast.b<=ag.a+1 and ag.b<=first.a+1 and
         [meta[x][1] for x in main[i+2+expected:i+4+expected]]==["ZerosLike","ZerosLike"],True)
    if move:
        mark(out,tag,"input copy placement",move==main[i+2] and t.parents[move.key]==t.non_event[idx-1].key
             and cast.b<=move.a+1 and move.b<=ag.a+1,True)
    pieces = defaultdict(list)
    for x in t.by_q[q.key]:
        if x.key == ag.key and x.n=="MEMCPY_ASYNC" and t.hw[x][2]!=4:
            pieces[x.sid].append(x)
    checks = {(x.sid,x.task):x for x in t.ctask if ag.a-1<=x.a<ag.b and x.n=="Memcpy"}
    sides = defaultdict(list)
    for s,items in pieces.items():
        for x in items:
            y = checks.pop((s,x.task))
            sig = t.ctask[y]
            lane = "sio" if sig[5]=="SIO" else "local" if s==45 else "aux"
            d = tag["device"]-6
            mark(out,tag,"AG DMA signature",sig,(13 if lane=="aux" else 45,"Memcpy",t.hw[x][2],
                d,1-d if lane=="sio" else d,"SIO" if lane=="sio" else "ON_CHIP","SDMA"))
            mark(out,tag,"AG DMA timestamp",abs(x.a-y.a)<=1 and abs(x.b-y.b)<=1,True)
            sides[lane].append(sig[2])
    chunk = 100*2**20
    lengths = [min(chunk,2*N-i*chunk) for i in range(29)]
    mark(out,tag,"unmatched AllGather DMA tasks",len(checks),0)
    for lane in ("local","sio","aux"):
        mark(out,tag,"AG pieces "+lane,sides[lane],lengths)
    out["staging"].append(dict(**tag,cast_task=cast.task,cast_end_ns=cast.b,
        copy_task=move.task if move else "",copy_start_ns=move.a if move else "",
        copy_end_ns=move.b if move else "",input_copy_ms=move.dt/1e6 if move else 0,
        ag_cid=q.key,ag_start_ns=ag.a,ag_end_ns=ag.b,ag_ms=ag.dt/1e6,
        first_zero_ns=first.a,cast_to_zero_ms=(first.a-t.csv[cast].b)/1e6,split_sha=digest(sides)))
    return move


def step_metrics(t,tag,arm,meta,stage,out,seq):
    step = tag["step"]
    by = defaultdict(list)
    for x in sorted(meta):
        by[x.sid].append(x)
    n = 12602+(step==4)+(tag["device"]==7)
    mark(out,tag,"step kernel count",len(meta),n)
    replay_ids = [s for s,v in by.items() if s!=MAIN and len(v)==REPLAY]
    mark(out,tag,"replay stream count",len(replay_ids),1)
    replay = replay_ids[0] if replay_ids else None
    aux_ids = sorted(s for s in by if s not in (MAIN,replay))
    mark(out,tag,"auxiliary stream count",len(aux_ids),int(arm!="B"))
    side = aux_ids[0] if aux_ids else None
    aux = [x for s in aux_ids for x in by[s]]
    for s,xs in sorted(by.items()):
        mark(out,tag,f"stream {s} vs launch order",xs==sorted(xs,key=t.order),True)
        role = "main" if s==MAIN else "recompute" if s==replay else "auxiliary"
        out["streams"].append(dict(**tag,stream=s,role=role,kernels=len(xs),
            signature=digest([meta[x] for x in xs]),mix_sha=digest([t.mix[x] for x in xs]),
            kernel_union_ms=union(xs)/1e6,types=packed(Counter(meta[x][1] for x in xs))))
    # Merge the observed main and auxiliary streams using queue ID, then actual CANN start.
    # Never insert kernels by operator name or presumed frame position.
    logical = sorted((x for x in meta if x.sid!=replay),key=t.order)
    recompute = by.get(replay,[])
    mark(out,tag,"kernel source step",sorted({t.source[t.parents[x.key]] for x in meta}),[step])
    mark(out,tag,"unique logical ordering",len(set(t.order(x) for x in logical)),len(logical))
    signature = [[meta[x] for x in seq0] for seq0 in (logical,recompute)]
    for r,items in (("logical",logical),("replay",recompute)):
        seq[r].extend((step,t.ordinal[t.parents[x.key]],meta[x],t.mix[x]) for x in items)
    seq["stream"].append((step,[(s,digest([meta[x] for x in xs])) for s,xs in sorted(by.items())]))
    ag = one((x for x in t.b["comm"] if t.comm[x][0]=="hcom_allGather" and
              t.source[t.parents[x.key]]==step),tag,"AG")
    move = staging(t,tag,meta,by[MAIN],ag,out)
    completed = inspect_frames(t,tag,arm,meta,logical,side,out)
    cpu = t.cpu[step-4]
    start = cpu.a+ns(stage["Preparing"])
    end = start+ns(stage["Stage"])
    free = t.free.cover(start,end)
    delta = free-ns(stage["Free"])
    mark(out,tag,"step device",int(stage["Device_id"]),tag["device"])
    mark(out,tag,"stage Free discrepancy <=1us",abs(delta)<=1000,True)
    forward = one((x for x in t.b["ranking_forward_and_loss"] if x.inside(cpu)),tag,"forward")
    input_free = sum(t.free.cover(max(start,x.a),min(end,x.b)) for x in t.b["jagged_input_and_h2d"]
                     if x.b>start and x.a<end)
    # Use kernel_details as the demand gate does. Trace microsecond rounding can
    # move individual ends by 1 ns. Keep an independent trace union as well.
    whole = union(t.csv[x] for x in meta)
    trace_union = union(meta)
    out["steps"].append(dict(**tag,frames=completed,kernels=len(meta),main=len(by[MAIN]),
        replay=len(recompute),auxiliary=len(aux),replay_stream=replay,auxiliary_stream=side,
        streams=packed({s:len(items) for s,items in by.items()}),logical_sha=digest(signature),
        inventory_sha=digest(sorted(meta.values())),union_ms=whole/1e6,trace_union_ms=trace_union/1e6,
        union_diff_ns=trace_union-whole,main_ms=union(t.csv[x] for x in by[MAIN])/1e6,
        replay_ms=union(t.csv[x] for x in recompute)/1e6,auxiliary_ms=union(t.csv[x] for x in aux)/1e6,
        overlap_ms=(sum(t.csv[x].dt for x in meta)-whole)/1e6,host_forward_ms=forward.dt/1e6,
        stage_ms=(end-start)/1e6,computing_ms=ns(stage["Computing"])/1e6,free_ms=ns(stage["Free"])/1e6,
        nonoverlap_comm_ms=ns(stage["Communication(Not Overlapped)"])/1e6,
        input_free_ms=input_free/1e6,noninput_free_ms=(free-input_free)/1e6,free_delta_ns=delta,
        stage_copy=int(move is not None),cast_to_zero_ms=out["staging"][-1]["cast_to_zero_ms"]))
    return signature


def check_fixture(out, tag, refs):
    for code, fields in (
        ("submitted",("enqueue","non_event","op_sha","hostargs","handle","copies","acl_sha",
                      "comm","comm_sha","event_wait","event_record","kernels","logical_sha")),
        ("steps",("kernels","main","replay","logical_sha","union_ms","cast_to_zero_ms")),
        ("intervals",("primary_ms","div_ms","div_on_primary_ms","inverse_ms","inverse_on_primary_ms",
                      "inverse_on_main_ms","first_wait_ms","second_wait_ms","second_tail_ms",
                      "second_free_ms","sort_to_gather1_ms","sort_to_gather2_ms"))):
        def same(x):
            return x["run"]==tag["run"] and int(x["device"])==tag["device"]
        subset = [x for x in out[code] if same(x)]
        old = [x for x in refs["windows" if code=="intervals" else code] if same(x)]
        mark(out,tag,"fixture "+code+" rows",len(subset),len(old))
        for row in subset:
            ref = one((x for x in old if not "step" in row or int(x["step"])==row["step"]),tag,code)
            for name in fields:
                before = ref[{"sort_to_gather1_ms":"first_ms",
                              "sort_to_gather2_ms":"first_to_second_ms"}.get(name,name)]
                value = row[name]
                expected = type(value)(before)
                mark(out,row,"fixture "+name,value,expected)


def process(run,device,data,refs,out):
    tag = dict(run=run,device=device)
    arm = run[-1].upper()
    t = Trace(data[FILES[0]])
    record, seq = submissions(t,tag,out)
    groups = t.kernels(data[FILES[1]],device)
    mark(out,tag,"c10d count",len(t.b["c10d::_allgather_base_"]),3)
    stages = list(csvrows(data[FILES[2]]))
    require([int(r["Step"])+1 for r in stages] == list(STEPS),tag,"step CSV")
    seq.update(logical=[],replay=[],stream=[])
    signatures = []
    for step,stage in zip(STEPS,stages):
        row = dict(**tag,step=step)
        signatures.append(step_metrics(t,row,arm,groups[step],stage,out,seq))
    out["submitted"].append(dict(**record,kernels=sum(map(len,groups.values())),
        logical_sha=digest(signatures),logical_by_queue_sha=digest(seq["logical"]),
        replay_by_queue_sha=digest(seq["replay"]),raw_stream_sha=digest(seq["stream"]),
        aten_sha=digest(seq["aten"]),physical_noncompute_sha=digest(seq["noncompute"])))
    if refs:
        check_fixture(out,tag,refs)
    return seq
