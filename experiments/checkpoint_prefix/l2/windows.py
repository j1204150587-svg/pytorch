"""Logical landmarks recovered through producer queue order, never by device start order across streams."""
from collections import Counter, defaultdict
from ingest import MAIN, EVENT, intersection, union, packed

TYPES = ("Cast","Cast","Sort","Cast","ZerosLike","Fill","LinearIndex","ScatterElementsV2","FloorDiv","GatherV3",
         "MemSet","Cumsum","Cast","GroupedMatmul","Slice","Swish","Slice","Mul","GroupedMatmul",
         "Range","ScatterElements","GatherV3")
LABELS = ("score","pre","sort_core","sort","zero","fill","linear","primary","div","gather1","memset","cumsum","cast",
          "gmm1","slice1","swish","slice2","mul","gmm2","range","inverse","gather2")
EARLY = ("zero","fill","linear","primary")
LATE = ("range","inverse")
MOVED = {"B":(), "P":LATE, "F":EARLY, "J":EARLY+LATE}


def policies(arm):
    return arm in ("F","J"),arm in ("P","J")


def controls(arm):
    pre, priv = policies(arm)
    return (2*pre+4*priv, 2*pre+2*priv)



REPLAY = 2688


def mark(out, tag, test, actual, expected):
    if actual != expected:
        out["issues"].append(dict(**{f:tag.get(f,"") for f in ("run","device","step","frame")},
            test=test, actual=packed(actual), expected=packed(expected)))
        return False
    return True


def append_link(t, x, tag, role, table):
    q,pop,api = t.link(x)
    outer, inner = t.producer_scope.get(q.key, (None,None))
    scope = t.functional.get(q.key)
    table.append(dict(**tag,role=role,name=x.n,stream=x.sid,task=x.task,cid=q.key,
        queue=q.n,slot=t.ordinal[q.key],producer=q.sid,consumer=pop.sid,
        event_cpu=scope.n if scope else "",event_cpu_start_ns=scope.a if scope else "",
        event_cpu_end_ns=scope.b if scope else "",
        enqueue_ns=q.a,enqueue_end_ns=q.b,dequeue_ns=pop.a,dequeue_end_ns=pop.b,
        connection=x.key,api=api.n,api_ns=api.a,api_end_ns=api.b,
        start_ns=x.a,end_ns=x.b,enqueue_us=q.dt/1e3,signed_wait_us=(pop.a-q.b)/1e3,
        service_us=pop.dt/1e3,api_us=api.dt/1e3,dequeue_lead_us=(x.a-pop.b)/1e3,
        hardware_us=x.dt/1e3,consumer_to_api_us=(api.a-pop.a)/1e3,
        outer_aten=outer.n if outer else "",inner_aten=inner.n if inner else "",
        outer_prepare_us=(q.a-outer.a)/1e3 if outer else "",
        inner_prepare_us=(q.a-inner.a)/1e3 if inner else ""))


def events(t, tag, arm, side, k, out):
    """An explicit PyTorch scope, queue boundaries, ACL and hardware must all agree."""
    prefix,private = policies(arm)
    pre,sort,src,zero,fill,primary,div,g1,mem,cast,first,last,rg,inv,g2 = (
        k[z] for z in ("pre","sort_core","sort","zero","fill","primary","div","gather1",
                       "memset","cast","gmm1","gmm2","range","inverse","gather2"))
    qid = lambda x: t.parents[x.key]
    slot = lambda x: t.ordinal[qid(x)]
    eq = lambda x: t.eq[qid(x)]
    cpu = eq(pre).sid
    obs = t.between(pre,g2)
    rec,wt = "EVENT_RECORD","EVENT_WAIT"
    plans = [
        (prefix, "prefix_mark",rec,MAIN,pre,sort),
        (private,"sort_record",rec,MAIN,src,zero),
        (prefix, "prefix_wait",wt,side,src,zero),
        (private,"div_record",rec,MAIN,div,g1),
        (prefix, "join1_record",rec,side,g1,mem),
        (prefix, "join1",wt,MAIN,g1,mem),
        (private,"cast_record",rec,MAIN,cast,first),
        (private,"inverse_input_wait",wt,side,last,rg),
        (private,"join2_record",rec,side,inv,g2),
        (private,"join2",wt,MAIN,inv,g2),
    ]
    roles,found = {},{}
    actual = [x for x in obs if qid(x) in t.functional]
    records,waits = controls(arm)
    mark(out,tag,"all waits in window",sum(x.n==wt for x in obs),waits)
    mark(out,tag,"all explicit events in window",len(actual),records+waits)
    mark(out,tag,"explicit event CPU scopes distinct",
         len({t.functional[qid(x)] for x in actual}),len(actual))
    for enabled,name,op,sid,before,after in plans:
        if not enabled:
            continue
        matches = [x for x in actual if x.n==op and x.sid==sid and slot(x)==slot(after)
                   and qid(before)<qid(x)<qid(after)]
        if not mark(out,tag,name+" expected event slot",len(matches),1):
            continue
        x = matches[0]
        roles[x],found[name] = name,x
        scope = t.functional[qid(x)]
        host_ready = (eq(before).b<=scope.a+1 and scope.b<=eq(after).a+1 and
                      eq(x).inside(scope) and scope.sid==cpu and
                      scope.n==("Event::wait" if op==wt else "Event::record"))
        mark(out,tag,name+" CPU scope",host_ready,True)
        ordered = ((x.sid!=before.sid or before.b<=x.a+1) and
                   (x.sid!=after.sid or x.b<=after.a+1))
        mark(out,tag,name+" stream order",ordered,True)
    mark(out,tag,"functional events in queue order",[roles.get(x,"unknown") for x in actual],
         [p[1] for p in plans if p[0]])
    for x in obs:
        append_link(t,x,tag,roles.get(x,"other"),out["events"])
    if len(found)!=records+waits:
        return found

    def edge(name,record,wait,producer,consumer):
        r,w = found[record],found[wait]
        # Waiting may have started before the published record. Its end is decisive.
        device_ok = producer.b<=r.a+1 and r.b<=w.b+1 and w.b<=consumer.a+1
        cpu_ok = (eq(producer).b<=eq(r).a+1 and eq(r).b<=eq(w).a+1 and
                  eq(w).b<=eq(consumer).a+1 and t.api[r.key].b<=t.api[w.key].a+1)
        mark(out,tag,name+" device dependency",device_ok,True)
        mark(out,tag,name+" host dependency",cpu_ok,True)
        out["edges"].append(dict(**tag,edge=name,producer_stream=producer.sid,
            producer_task=producer.task,producer_end_ns=producer.b,record_stream=r.sid,
            record_task=r.task,record_cid=qid(r),record_connection=r.key,
            record_start_ns=r.a,record_end_ns=r.b,wait_stream=w.sid,wait_task=w.task,
            wait_cid=qid(w),wait_connection=w.key,wait_start_ns=w.a,wait_end_ns=w.b,
            consumer_stream=consumer.sid,consumer_task=consumer.task,consumer_start_ns=consumer.a,
            record_to_wait_end_us=(w.b-r.b)/1e3,wait_end_to_consumer_us=(consumer.a-w.b)/1e3,
            cpu_order=cpu_ok,device_order=device_ok))

    if prefix:
        edge("prefix_source","prefix_mark","prefix_wait",pre,zero)
        edge("prefix_result","join1_record","join1",primary,mem)
        mark(out,tag,"origin work before prefix join",g1.b<=found["join1"].a+1,True)
        mark(out,tag,"prefix before both sort kernels",found["prefix_mark"].b<=sort.a+1,True)
    if private:
        edge("inverse_source","sort_record","inverse_input_wait",src,rg)
        edge("inverse_result","join2_record","join2",inv,g2)
        mark(out,tag,"origin work before inverse join",last.b<=found["join2"].a+1,True)
    if prefix and private:
        mark(out,tag,"same lane reused after prefix publication",
             found["join1_record"].b<=found["inverse_input_wait"].a+1,True)

    protections = [x for x in t.protections.get(cpu,()) if eq(pre).b<=x.a and x.b<=eq(g2).a]
    mark(out,tag,"all record_stream CPU calls",len(protections),4*prefix+3*private)
    def protect(name,left,right,expected):
        scopes = [x for x in protections if eq(left).b<=x.a and x.b<=eq(right).a]
        mark(out,tag,name+" record_stream count",len(scopes),expected)
        for index,x in enumerate(scopes):
            out["registrations"].append(dict(**tag,role=name,index=index,tid=cpu,
                preceding_cid=qid(left),following_cid=qid(right),
                start_ns=x.a,end_ns=x.b,duration_us=x.dt/1e3))
    if prefix:
        protect("prefix_float",found["prefix_wait"],zero,1)
        protect("prefix_integer",zero,fill,1)
        protect("prefix_outputs",found["join1"],mem,2)
    if private:
        protect("inverse_input",found["inverse_input_wait"],rg,1)
        protect("inverse_outputs",found["join2"],g2,2)
    if prefix or private:
        out["coverage"].append(dict(**tag,prefix=int(prefix),private=int(private),
            **{p[1]:qid(found[p[1]]) if p[1] in found else "" for p in plans},
            record_stream_calls=len(protections),other_records=len(obs)-len(found)))
    return found


def frame(t, tag, arm, side, k, out):
    score,pre,sort,src,zero,fill,linear,primary,div,g1,mem,cs,cast,first,_,_,_,_,last,rg,inv,g2 = (
        k[z] for z in LABELS)
    for label in LABELS:
        append_link(t,k[label],tag,label,out["links"])
    q = lambda x: t.parents[x.key]
    for name,x,y in (("sort pair",sort,src),("scatter pair",linear,primary),("cumsum pair",mem,cs)):
        mark(out,tag,name+" single queue item",q(x)==q(y),True)
    mark(out,tag,"scatter API",t.eq[q(primary)].n,"Enqueue@aclnnScatterAdd")
    mark(out,tag,"cumsum API",t.eq[q(cs)].n,"Enqueue@aclnnCumsum")
    mark(out,tag,"sort anchor",src.n.startswith("aclnnSort_"),True)
    checks = {"score":"aclnnInplaceCopy","pre":"aclnnInplaceCopy","sort_core":"aclnnSort",
              "zero":"aclnnInplaceZero","fill":"aclnnInplaceFillScalar","div":"aclnnFloorDivides",
              "gather1":"aclnnIndexSelect","gather2":"aclnnIndexSelect","range":"aclnnArange",
              "inverse":"aclnnInplaceScatter"}
    for name,queue in checks.items():
        mark(out,tag,name+" queue",t.eq[q(k[name])].n,"Enqueue@"+queue)
    producer = t.eq[q(pre)].sid
    mark(out,tag,"producer thread",all(t.eq[q(x)].sid==producer for x in k.values()),True)
    # Preserve actual launch order per lane. Disjoint branches can overlap.
    for sid in sorted({x.sid for x in k.values()}):
        group = [x for x in k.values() if x.sid==sid]
        mark(out,tag,f"stream {sid} task timing",all(x.b<=y.a+1 for x,y in zip(group,group[1:])),True)
    for x,y in ((score,pre),(pre,sort),(sort,src),(pre,zero),(zero,fill),(fill,linear),
                (linear,primary),(src,div),(div,g1),(g1,mem),(primary,mem),(mem,cs),
                (cs,cast),(cast,first),(first,last),(rg,inv),(src,inv),(inv,g2),(last,g2)):
        mark(out,tag,f"ready {x.n} to {y.n}",x.b<=y.a+1,True)
    found = events(t,tag,arm,side,k,out)
    w1,w2 = found.get("join1"),found.get("join2")
    iw,pw = found.get("inverse_input_wait"),found.get("prefix_wait")
    first_ready = max(primary.b,g1.b)
    main = [x for x in k.values() if x.sid==MAIN]
    def covered(x):
        return union([z for z in main if z!=x],x.a,x.b)
    # MemSet is the first kernel in the Cumsum submission.
    setup = (zero,fill,linear,primary)
    # The initial Cast ends before either branch. Starting after Sort would
    # omit the very interval the new source fence is intended to expose.
    overlap_sort = sum(intersection(x,y) for x in setup for y in (sort,src))
    overlap_collect = sum(intersection(x,y) for x in setup for y in (div,g1))
    times = dict(early=cs.b-pre.b,early_free=t.free.cover(pre.b,cs.b),
        early_to_gather2=g2.a-pre.b,early_overlap=overlap_sort+overlap_collect,
        prefix_on_sort=overlap_sort,prefix_on_collect=overlap_collect,
        primary_on_sort=intersection(primary,sort)+intersection(primary,src),
        fill_on_sort=intersection(fill,sort),linear_on_sort=intersection(linear,sort),
        fill_on_range=intersection(fill,rg),pre_to_zero=zero.a-pre.b,pre_to_sort=sort.a-pre.b,
        host_pre_to_cumsum=t.eq[q(cs)].a-t.eq[q(pre)].b,
        host_pre_to_gather2=t.eq[q(g2)].a-t.eq[q(pre)].b,
        sort_to_gather1=g1.a-src.b,sort_to_memset=mem.a-src.b,
        sort_to_cumsum_end=cs.b-src.b,fill_to_memset=mem.a-fill.b,
        linear_to_cumsum_end=cs.b-linear.a,sort_to_gmm1=first.a-src.b,
        gmm1_to_gmm2_end=last.b-first.a,second_tail=g2.a-last.b,
        sort_to_gather2=g2.a-src.b,sort_to_gather2_end=g2.b-src.b,
        sort_to_gather2_free=t.free.cover(src.b,g2.a),first_free=t.free.cover(src.b,mem.a),
        second_free=t.free.cover(last.b,g2.a),first_tail=mem.a-g1.b,
        first_ready_gap=mem.a-first_ready,second_ready_gap=g2.a-max(inv.b,last.b),
        input_to_linear=linear.a-fill.b,primary_slack=g1.b-primary.b,
        inverse_slack=last.b-inv.b,div_on_primary=intersection(div,primary),
        gather1_on_primary=intersection(g1,primary),
        first_overlap=sum(intersection(x,y) for x in (linear,primary) for y in (div,g1)),
        inverse_on_primary=intersection(inv,primary),inverse_on_main=covered(inv),
        inverse_on_gmm1=intersection(inv,first),inverse_on_gmm2=intersection(inv,last),
        range_on_main=covered(rg),primary_on_main=covered(primary),
        first_wait=w1.dt if w1 else 0,second_wait=w2.dt if w2 else 0,
        first_wait_on_primary=intersection(w1,primary) if w1 else 0,
        second_wait_on_inverse=intersection(w2,inv) if w2 else 0,
        source_wait=sum(e.dt for e in (pw,iw) if e),first_source_wait=pw.dt if pw else 0,
        inverse_source_wait=iw.dt if iw else 0,
        host_sort_to_cumsum=t.eq[q(cs)].a-t.eq[q(src)].b,
        host_sort_to_gather2=t.eq[q(g2)].a-t.eq[q(src)].b)
    times.update({name:k[name].dt for name in LABELS})
    raw = dict(**tag,pre_task=pre.task,pre_end_ns=pre.b,sort_task=sort.task,
        sort_start_ns=sort.a,zero_task=zero.task,zero_start_ns=zero.a,fill_task=fill.task,
        fill_start_ns=fill.a,fill_end_ns=fill.b,linear_task=linear.task,linear_start_ns=linear.a,
        primary_stream=primary.sid,div_stream=div.sid,inverse_stream=inv.sid,
        primary_task=primary.task,div_task=div.task,gather1_task=g1.task,memset_task=mem.task,
        inverse_task=inv.task,gather2_task=g2.task,sort_end_ns=src.b,primary_start_ns=primary.a,
        primary_end_ns=primary.b,gather1_start_ns=g1.a,gather1_end_ns=g1.b,memset_start_ns=mem.a,
        cumsum_end_ns=cs.b,gmm2_end_ns=last.b,inverse_start_ns=inv.a,inverse_end_ns=inv.b,
        gather2_start_ns=g2.a,join1_task=w1.task if w1 else "",join2_task=w2.task if w2 else "")
    # Lead measured against the fork, not each task's own device start. A late
    # consumer here is a diagnostic only, since other work may still be in flight.
    fork = (sort,src,zero,fill,linear,primary,div,g1)
    slowest = max(fork,key=lambda x:t.pops[q(x)].b)
    raw.update(fork_last_cid=q(slowest),fork_last_dequeue_end_ns=t.pops[q(slowest)].b,
               fork_lead_us=(pre.b-t.pops[q(slowest)].b)/1e3)
    for name in ("score","pre","sort_core","zero","fill","linear","primary","div","gather1","memset","inverse","gather2"):
        x = k[name]
        raw[name+"_lead_us"] = (x.a-t.pops[q(x)].b)/1e3
    out["frames"].append(dict(**raw,**{name+"_us":v/1e3 for name,v in times.items()}))
    return times


def inspect_frames(t, tag, arm, meta, logical, side, out):
    cs = [i for i,x in enumerate(logical) if meta[x][1] == "Cumsum"]
    mark(out,tag,"Cumsum count",len(cs),28)
    sums, expected, roles = Counter(), set(), {}
    first_n, second_n, completed = 0,0,0
    full,starts = [],[]
    sort_n = 0
    for j,anchor in enumerate(cs):
        slot = dict(**tag,frame=j)
        frame_kernels = logical[max(0,anchor-11):anchor+11]
        types = tuple(meta[x][1] for x in frame_kernels)
        if not mark(out,slot,"landmarks",types,TYPES):
            out["unexpected"].append(dict(**slot,logical_slot=anchor,observed=packed(types)))
            continue
        k = dict(zip(LABELS,frame_kernels))
        roles.update({x:(j,z) for z,x in k.items()})
        for z in MOVED[arm]:
            expected.add(k[z])
        mark(out,slot,"AI_CPU inverse",meta[k["inverse"]][2],"AI_CPU")
        times = frame(t,slot,arm,side,k,out)
        sums.update(times)
        sort_n += int(times["prefix_on_sort"]>0)
        starts.append(k["pre"].b)
        completed += 1
        first_n += int(intersection(k["primary"],k["gather1"])>0)
        second_n += int(k["inverse"].b<=k["gmm2"].b+1)
        full.append((k["sort"].b,k["gather2"].b))
    for idx,x in enumerate(logical):
        keep = x in expected
        correct = x.sid==side if keep else x.sid==MAIN
        if x.sid != MAIN or keep:
            j,z = roles.get(x,(-1,"other"))
            out["placement"].append(dict(**tag,frame=j,logical_slot=idx,role=z,kind=meta[x][1],
                queue=t.parents[x.key],name=x.n,stream=x.sid,task=x.task,
                expected="auxiliary" if keep else "main",correct=correct))
        if not correct:
            mark(out,tag,"stream at logical slot "+str(idx),[x.sid,x.n],
                 ["auxiliary" if keep else MAIN,x.n])
    mark(out,tag,"moved kernel count",sum(x.sid!=MAIN for x in logical),28*len(MOVED[arm]))
    mark(out,tag,"nonoverlapping forward frames",all(a[1]<=b[0]+1 for a,b in zip(full,full[1:])),True)
    mark(out,tag,"nonoverlapping early anchors",all(a[1]<=b+1 for a,b in zip(full,starts[1:])),True)
    if completed:
        out["intervals"].append(dict(**tag,frames=completed,primary_gather_overlaps=first_n,
            prefix_sort_overlaps=sort_n,early_forward_span_ms=(full[-1][1]-starts[0])/1e6,
            inverse_ready_before_gmm2=second_n,forward_span_ms=(full[-1][1]-full[0][0])/1e6,
            **{name+"_ms":v/1e6 for name,v in sums.items()},
            primary_gather_pct=100*sums["gather1_on_primary"]/max(1,sums["gather1"]),
            div_gather_overlap_pct=100*sums["first_overlap"]/max(1,sums["div"]+sums["gather1"]),
            inverse_main_pct=100*sums["inverse_on_main"]/max(1,sums["inverse"])))
    return completed
