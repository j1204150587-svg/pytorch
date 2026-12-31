"""Logical landmarks recovered through producer queue order, never by device start order across streams."""
from collections import Counter, defaultdict
from ingest import MAIN, EVENT, intersection, union, packed

TYPES = ("Cast","ZerosLike","Fill","LinearIndex","ScatterElementsV2","FloorDiv","GatherV3",
         "MemSet","Cumsum","Cast","GroupedMatmul","Slice","Swish","Slice","Mul","GroupedMatmul",
         "Range","ScatterElements","GatherV3")
LABELS = ("sort","zero","fill","linear","primary","div","gather1","memset","cumsum","cast",
          "gmm1","slice1","swish","slice2","mul","gmm2","range","inverse","gather2")
MOVED = {"B":(), "S":("linear","primary","range","inverse"), "E":("div","range","inverse")}
REPLAY = 2688


def mark(out, tag, test, actual, expected):
    if actual != expected:
        out["issues"].append(dict(**{f:tag.get(f,"") for f in ("run","device","step","frame")},
            test=test, actual=packed(actual), expected=packed(expected)))
        return False
    return True


def append_link(t, x, tag, role, table):
    q,pop,api = t.link(x)
    table.append(dict(**tag,role=role,name=x.n,stream=x.sid,task=x.task,cid=q.key,
        queue=q.n,slot=t.ordinal[q.key],producer=q.sid,consumer=pop.sid,
        enqueue_ns=q.a,enqueue_end_ns=q.b,dequeue_ns=pop.a,dequeue_end_ns=pop.b,
        connection=x.key,api=api.n,api_ns=api.a,api_end_ns=api.b,
        start_ns=x.a,end_ns=x.b,enqueue_us=q.dt/1e3,signed_wait_us=(pop.a-q.b)/1e3,
        service_us=pop.dt/1e3,api_us=api.dt/1e3,dequeue_lead_us=(x.a-pop.b)/1e3,
        hardware_us=x.dt/1e3))


def events(t, tag, arm, side, k, out):
    src, fill, primary, div = (k[z] for z in ("sort","fill","primary","div"))
    g1, zero, last, inv, g2 = (k[z] for z in ("gather1","memset","gmm2","inverse","gather2"))
    all_events = t.between(src,g2)
    role = {}
    waits = [e for e in all_events if e.n == "EVENT_WAIT"]
    home = [e for e in waits if e.sid == MAIN]
    away = [e for e in waits if e.sid != MAIN]
    # Preserve the observed waits even on a premature merge. Report its actual queue slot.
    mark(out,tag,"main waits per frame",len(home),0 if arm == "B" else 2)
    mark(out,tag,"auxiliary waits per frame",len(away),{"B":0,"E":1,"S":2}[arm])
    qid = lambda x: t.parents[x.key]
    def label(name, s):
        role[s] = name
        return s

    def join(name, wait, before, after, completed):
        if not wait:
            return
        label(name,wait)
        mark(out,tag,name+" order", qid(before)<qid(wait)<qid(after) and
             before.b<=wait.a+1 and completed.b<=wait.b+1 and wait.b<=after.a+1,True)
        refs = [x for x in all_events if x.n=="EVENT_RECORD" and x.sid==side
                and qid(completed)<qid(x)<qid(wait) and completed.b<=x.a+1 and x.b<=wait.b+1]
        if mark(out,tag,name+" earlier side record",bool(refs),True):
            label(name+"_record",refs[-1])

    first = home[0] if home else None
    second = home[1] if len(home)>1 else None
    if arm != "B":
        if arm == "S":
            join("join1",first,g1,zero,primary)
        else:
            join("join1",first,primary,g1,div)
        join("join2",second,last,g2,inv)
        if away:
            begin = k["linear"] if arm=="S" else div
            predecessor = fill if arm=="S" else src
            source = label("input_wait",away[0])
            refs = [x for x in all_events if x.n=="EVENT_RECORD" and x.sid==MAIN and
                    qid(predecessor)<qid(x)<qid(source) and predecessor.b<=x.a+1 and x.b<=source.b+1]
            if mark(out,tag,"source record before task",bool(refs),True):
                label("input_record",refs[-1])
            mark(out,tag,"source wait order",source.sid==side and
                 qid(source)<qid(begin) and predecessor.b<=source.b+1 and source.b<=begin.a+1,True)
        if arm=="S" and len(away)>1:
            second_src = label("inverse_input_wait",away[1])
            mark(out,tag,"inverse input wait order",second_src.sid==side and
                 qid(primary)<qid(second_src)<qid(inv) and src.b<=second_src.b+1 and
                 second_src.b<=inv.a+1,True)
            records = [e for e in t.between(src,k["zero"]) if e.n=="EVENT_RECORD" and
                       e.sid==MAIN and src.b<=e.a+1 and e.b<=second_src.b+1]
            if mark(out,tag,"sort result recorded",bool(records),True):
                label("sort_record",records[0])
    for x in all_events:
        append_link(t,x,tag,role.get(x,"other"),out["events"])
    return first,second,away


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
    for x,y in ((src,zero),(zero,fill),(fill,linear),(linear,primary),(src,div),
                (div,g1),(g1,mem),(primary,mem),(mem,cs),(cs,cast),(cast,first),
                (first,last),(rg,inv),(src,inv),(inv,g2),(last,g2)):
        mark(out,tag,f"ready {x.n} to {y.n}",x.b<=y.a+1,True)
    w1,w2,away = events(t,tag,arm,side,k,out)
    first_ready = max(primary.b,g1.b)
    main = [x for x in k.values() if x.sid==MAIN]
    def covered(x):
        return union([z for z in main if z!=x],x.a,x.b)
    # Endpoints are common to B and S. MemSet is the first kernel in the Cumsum submission.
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
        source_wait=sum(e.dt for e in away),first_source_wait=away[0].dt if away else 0,
        inverse_source_wait=away[1].dt if len(away)>1 else 0,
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
