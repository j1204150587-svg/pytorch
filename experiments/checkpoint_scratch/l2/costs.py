"""Exact per-frame interval accounting. The differences are descriptive, not additive training gains."""
from collections import Counter, defaultdict
from statistics import mean
from ingest import DEVICES, STEPS, Span, require, union
from windows import LABELS


def frame_costs(k):
    a, b = k["sort"].b, k["cumsum"].b
    c, d = k["gmm2"].b, k["gather2"].a
    first = [k[s] for s in LABELS[1:9]]
    second = [k["range"],k["inverse"]]
    require(a<=b<=c<=d and all(a-1<=x.a<=x.b<=b+1 for x in first),
            "invalid window for accounting",a,b,c,d)
    work = sum(x.dt for x in first)
    busy = union(first,a,b)
    following = sum(x.dt for x in second)
    in_tail = union(second,c,d)
    # An interval shared by two branches is counted twice in 'work', once in 'busy'.
    # The second branch can run entirely before GMM2 ends.
    return Counter(first=b-a,setup=k["zero"].dt+k["fill"].dt,
        scatter=k["linear"].dt+k["primary"].dt,collect=k["div"].dt+k["gather1"].dt,
        prefix=k["memset"].dt+k["cumsum"].dt,first_work=work,first_overlap=work-busy,
        first_gap=b-a-busy,middle=c-b,second=d-c,second_work=following,
        second_outside_tail=following-in_tail,second_gap=d-c-in_tail,all=d-a)


def account(out, fixture=False):
    frames = defaultdict(dict)
    for r in out["links"]:
        tag = r["run"],int(r["device"]),int(r["step"]),int(r["frame"])
        require(r["role"] not in frames[tag], "duplicate link",tag)
        frames[tag][r["role"]] = Span(int(r["start_ns"]),int(r["end_ns"]),int(r["stream"]),
                                       r["name"],int(r["connection"]),int(r["task"]))
    sums = defaultdict(Counter)
    for tag,k in frames.items():
        require(tuple(k)==LABELS,"incomplete frame",tag)
        sums[tag[:3]].update(frame_costs(k))
    for r in out["intervals"]:
        key = r["run"],int(r["device"]),int(r["step"])
        t = sums[key]
        for name,source in (("first","sort_to_cumsum_end_ms"),("all","sort_to_gather2_ms"),
                            ("second","second_tail_ms")):
            require(t[name]==round(float(r[source])*1e6),"window reconstruction",key,name)
        out["window_costs"].append(dict(run=key[0],device=key[1],step=key[2],
                                      **{name+"_ms":value/1e6 for name,value in t.items()}))
    pairs = [("db","de","BE")] if fixture else [("db","ds","BS"),("d2b","d2s","SB")]
    for left,right,order in pairs:
        for d in DEVICES:
            cells = []
            for step in STEPS:
                a,b = sums[left,d,step],sums[right,d,step]
                require(a and b,"missing side",left,right,d,step)
                delta = {f:a[f]-b[f] for f in a}
                require(delta["first"]==sum(delta[k] for k in ("setup","scatter","collect","prefix"))-
                        delta["first_overlap"]+delta["first_gap"],"first window did not reconcile")
                require(delta["second"]==delta["second_work"]-delta["second_outside_tail"]+
                        delta["second_gap"],"second window did not reconcile")
                require(delta["all"]==delta["first"]+delta["middle"]+delta["second"],"full window")
                cells.append(delta)
            means = {k:mean(x[k] for x in cells)/1e6 for k in cells[0]}
            out["contributions"].append(dict(order=order,control=left,candidate=right,device=d,
                first_net_ms=means["first"],setup_saved_ms=means["setup"],
                scatter_saved_ms=means["scatter"],collect_saved_ms=means["collect"],
                prefix_saved_ms=means["prefix"],new_first_overlap_ms=-means["first_overlap"],
                first_gap_saved_ms=means["first_gap"],middle_net_ms=means["middle"],
                second_net_ms=means["second"],second_work_saved_ms=means["second_work"],
                new_second_outside_tail_ms=-means["second_outside_tail"],
                second_gap_saved_ms=means["second_gap"],all_net_ms=means["all"]))
