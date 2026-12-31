"""Logical landmarks recovered through producer queue order, never by device start order across streams."""
from collections import Counter, defaultdict
from ingest import MAIN, EVENT, intersection, union, packed

TYPES = ("Cast","ZerosLike","Fill","LinearIndex","ScatterElementsV2","FloorDiv","GatherV3",
         "MemSet","Cumsum","Cast","GroupedMatmul","Slice","Swish","Slice","Mul","GroupedMatmul",
         "Range","ScatterElements","GatherV3")
LABELS = ("sort","zero","fill","linear","primary","div","gather1","memset","cumsum","cast",
          "gmm1","slice1","swish","slice2","mul","gmm2","range","inverse","gather2")
MOVED = {"B":(), "P":("range","inverse")}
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
    table.append(dict(**tag,role=role,name=x.n,stream=x.sid,task=x.task,cid=q.key,
        queue=q.n,slot=t.ordinal[q.key],producer=q.sid,consumer=pop.sid,
        enqueue_ns=q.a,enqueue_end_ns=q.b,dequeue_ns=pop.a,dequeue_end_ns=pop.b,
        connection=x.key,api=api.n,api_ns=api.a,api_end_ns=api.b,
        start_ns=x.a,end_ns=x.b,enqueue_us=q.dt/1e3,signed_wait_us=(pop.a-q.b)/1e3,
        service_us=pop.dt/1e3,api_us=api.dt/1e3,dequeue_lead_us=(x.a-pop.b)/1e3,
        hardware_us=x.dt/1e3,consumer_to_api_us=(api.a-pop.a)/1e3,
        outer_aten=outer.n if outer else "",inner_aten=inner.n if inner else "",
        outer_prepare_us=(q.a-outer.a)/1e3 if outer else "",
        inner_prepare_us=(q.a-inner.a)/1e3 if inner else ""))


def events(t,tag,arm,side,k,out):
    """Match functional events by launch slot, stream and precedence.
    Record_stream and the allocator can add other records. Keep and report them.
    """
    src,last,rg,inv,g2 = (k[z] for z in ("sort","gmm2","range","inverse","gather2"))
    qid = lambda x: t.parents[x.key]
    slot = lambda x: t.ordinal[qid(x)]
    obs = t.between(src,g2)
    role = {}
    waits = [x for x in obs if x.n=="EVENT_WAIT"]
    mark(out,tag,"all waits in window",len(waits),0 if arm=="B" else 2)
    if arm=="B":
        for x in obs:
            append_link(t,x,tag,"other",out["events"])
        return None,None,[]
    rec,wt = "EVENT_RECORD","EVENT_WAIT"
    targets = [
        ("sort_record",rec,MAIN,slot(src)+1,src,k["zero"]),
        ("div_record",rec,MAIN,slot(k["div"])+1,k["div"],k["gather1"]),
        ("cast_record",rec,MAIN,slot(k["cast"])+1,k["cast"],k["gmm1"]),
        ("inverse_input_wait",wt,side,slot(rg),last,rg),
        ("join2_record",rec,side,slot(g2),inv,g2),
        ("join2",wt,MAIN,slot(g2),inv,g2)]
    found = {}
    for name,op,sid,index,before,after in targets:
        matches = [x for x in obs if x.n==op and x.sid==sid and slot(x)==index and
                   qid(before)<qid(x)<qid(after)]
        if not mark(out,tag,name+" expected event slot",len(matches),1):
            continue
        x = matches[0]
        role[x] = name
        found[name] = x
        ready = ((x.sid!=before.sid or before.b<=x.a+1) and
                 (x.sid!=after.sid or x.b<=after.a+1))
        mark(out,tag,name+" stream order",ready,True)
    if len(found)==len(targets):
        sr,dr,cr,iw,jr,jw = found.values()
        mark(out,tag,"functional events in queue order",[role[x] for x in obs if x in role],
             list(found))
        mark(out,tag,"input producer to side",src.b<=sr.a+1 and sr.b<=iw.b+1 and
             iw.b<=rg.a+1 and rg.b<=inv.a+1 and src.b<=inv.a+1,True)
        mark(out,tag,"private write to main consumer",inv.b<=jr.a+1 and jr.b<=jw.b+1 and
             last.b<=jw.a+1 and jw.b<=g2.a+1,True)
        out["coverage"].append(dict(**tag,source_record=qid(sr),div_record=qid(dr),cast_record=qid(cr),
            input_wait=qid(iw),join_record=qid(jr),join_wait=qid(jw),
            source_to_wait_end_us=(iw.b-sr.b)/1e3,wait_end_to_range_us=(rg.a-iw.b)/1e3,
            inverse_to_gather_us=(g2.a-inv.b)/1e3,other_records=len(obs)-len(found)))
    for x in obs:
        append_link(t,x,tag,role.get(x,"other"),out["events"])
    return None,found.get("join2"),[x for x in waits if x.sid==side]


def frame(t, tag, arm, side, k, out):
    src,zero,fill,linear,primary,div,g1,mem,cs,cast,first,_,_,_,_,last,rg,inv,g2 = (
        k[z] for z in LABELS)
    for label in LABELS:
        append_link(t,k[label],tag,label,out["links"])
    q = lambda x: t.parents[x.key]
    for name,x,y in (("scatter pair",linear,primary),("cumsum pair",mem,cs)):
        mark(out,tag,name+" single queue item",q(x)==q(y),True)
    mark(out,tag,"scatter API",t.eq[q(primary)].n,"Enqueue@aclnnScatterAdd")
    mark(out,tag,"cumsum API",t.eq[q(cs)].n,"Enqueue@aclnnCumsum")
    mark(out,tag,"sort anchor",src.n.startswith("aclnnSort_"),True)
    for x,y in ((src,zero),(zero,fill),(fill,linear),(linear,primary),(primary,div),
                (div,g1),(g1,mem),(primary,mem),(mem,cs),(cs,cast),(cast,first),
                (first,last),(rg,inv),(src,inv),(inv,g2),(last,g2)):
        mark(out,tag,f"ready {x.n} to {y.n}",x.b<=y.a+1,True)
    w1,w2,away = events(t,tag,arm,side,k,out)
    first_ready = max(primary.b,g1.b)
    main = [x for x in k.values() if x.sid==MAIN]
    def covered(x):
        return union([z for z in main if z!=x],x.a,x.b)
    # Endpoints are common to B and P. MemSet is the first kernel in the Cumsum submission.
    times = dict(sort_to_gather1=g1.a-src.b,sort_to_memset=mem.a-src.b,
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
        source_wait=sum(e.dt for e in away),first_source_wait=0,
        inverse_source_wait=away[0].dt if away else 0,
        host_sort_to_cumsum=t.eq[q(cs)].a-t.eq[q(src)].b,
        host_sort_to_gather2=t.eq[q(g2)].a-t.eq[q(src)].b)
    times.update({name:k[name].dt for name in LABELS})
    raw = dict(**tag,primary_stream=primary.sid,div_stream=div.sid,inverse_stream=inv.sid,
        primary_task=primary.task,div_task=div.task,gather1_task=g1.task,memset_task=mem.task,
        inverse_task=inv.task,gather2_task=g2.task,sort_end_ns=src.b,primary_start_ns=primary.a,
        primary_end_ns=primary.b,gather1_start_ns=g1.a,gather1_end_ns=g1.b,memset_start_ns=mem.a,
        cumsum_end_ns=cs.b,gmm2_end_ns=last.b,inverse_start_ns=inv.a,inverse_end_ns=inv.b,
        gather2_start_ns=g2.a,join1_task=w1.task if w1 else "",join2_task=w2.task if w2 else "")
    for name in ("linear","primary","div","gather1","memset","inverse","gather2"):
        x = k[name]
        raw[name+"_lead_us"] = (x.a-t.pops[q(x)].b)/1e3
    out["frames"].append(dict(**raw,**{name+"_us":v/1e3 for name,v in times.items()}))
    return times


def inspect_frames(t, tag, arm, meta, logical, side, out):
    cs = [i for i,x in enumerate(logical) if meta[x][1] == "Cumsum"]
    mark(out,tag,"Cumsum count",len(cs),28)
    sums, expected, roles = Counter(), set(), {}
    first_n, second_n, completed = 0,0,0
    full = []
    for j,anchor in enumerate(cs):
        slot = dict(**tag,frame=j)
        frame_kernels = logical[max(0,anchor-8):anchor+11]
        types = tuple(meta[x][1] for x in frame_kernels)
        if not mark(out,slot,"landmarks",types,TYPES):
            out["unexpected"].append(dict(**slot,logical_slot=anchor,observed=packed(types)))
            continue
        k = dict(zip(LABELS,frame_kernels))
        roles.update({x:(j,z) for z,x in k.items()})
        for z in MOVED[arm]:
            expected.add(k[z])
        mark(out,slot,"AI_CPU inverse",meta[k["inverse"]][2],"AI_CPU")
        sums.update(frame(t,slot,arm,side,k,out))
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
    if completed:
        out["intervals"].append(dict(**tag,frames=completed,primary_gather_overlaps=first_n,
            inverse_ready_before_gmm2=second_n,forward_span_ms=(full[-1][1]-full[0][0])/1e6,
            **{name+"_ms":v/1e6 for name,v in sums.items()},
            primary_gather_pct=100*sums["gather1_on_primary"]/max(1,sums["gather1"]),
            div_gather_overlap_pct=100*sums["first_overlap"]/max(1,sums["div"]+sums["gather1"]),
            inverse_main_pct=100*sums["inverse_on_main"]/max(1,sums["inverse"])))
    return completed
