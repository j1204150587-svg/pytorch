"""In-memory event-order fixtures. These are never experiment records."""
from collections import defaultdict
import csv
from pathlib import Path
import unittest

from costs import account
from ingest import Ordered, Span, Trace
from windows import LABELS, TYPES, inspect_frames


def sample(fault=""):
    t = object.__new__(Trace)
    t.eq,t.api,t.pops,t.parents = {},{},{},{}
    t.events,t.event_keys,t.ordinal = [],[],{}
    t.free = Ordered([])
    logical,meta = [],{}
    tag = dict(run="unit",device=6,step=4)
    for frame in range(28):
        base = 2000+frame*2000
        hostile = fault if frame==2 else ""
        def add(n,sid,a,b,command,share=False,event=False):
            cid = len(t.eq)+(not share)
            key = len(t.api)+1
            qtime = cid*10
            t.eq[cid] = Span(qtime,qtime+1,21,"Enqueue@"+command,cid,-1)
            t.pops[cid] = Span(qtime+2,qtime+8,22,"Dequeue@"+command,cid,-1)
            t.api[key] = Span(qtime+3+2*share,qtime+4+2*share,22,"Node@launch",key,-1)
            t.parents[key] = cid
            t.ordinal[cid] = cid
            hw = Span(base+a,base+b,sid,n,key,key)
            if event:
                t.events.append(hw)
                t.event_keys.append(cid)
            else:
                z = TYPES[len(logical)%19]
                meta[hw] = (n,z,"AI_CPU" if z=="ScatterElements" else "AI")
                logical.append(hw)
        def rec(sid,a):
            add("EVENT_RECORD",sid,a,a+1,"record_event",event=True)
        def wait(sid,a,b):
            add("EVENT_WAIT",sid,a,b,"wait_event",event=True)
        add("aclnnSort_Cast",47,0,10,"aclnnSort")
        rec(47,10)
        add("ZerosLike",47,12,14,"zero")
        add("Fill",47,15,20,"fill")
        if hostile!="no_record":
            rec(47,21)
        wait(43,0,26 if hostile=="late_input" else 22)
        add("LinearIndex",43,24,28,"aclnnScatterAdd")
        add("ScatterElementsV2",47 if hostile=="wrong_stream" else 43,29,200,
            "aclnnScatterAdd",share=hostile!="extra_submit")
        add("FloorDiv",47,26,50,"div")
        if hostile=="early_join":
            rec(43,201)
            wait(47,52,203)
        add("GatherV3",47,52,155,"index")
        if hostile!="early_join":
            rec(43,201)
            wait(47,156,203)
        add("MemSet",47,204,207,"aclnnCumsum")
        add("Cumsum",47,208,213,"aclnnCumsum",share=True)
        add("Cast",47,214,218,"cast")
        add("GroupedMatmul",47,220,440,"mm1")
        for j,k in enumerate(("Slice","Swish","Slice","Mul")):
            add(k,47,441+j*10,449+j*10,k)
        add("GroupedMatmul",47,500,700,"mm2")
        wait(43,203,205)
        add("Range",43,210,225,"range")
        add("ScatterElements",43,227,385,"inverse")
        rec(43,386)
        if hostile!="no_join2":
            wait(47,700,701)
        add("GatherV3",47,702,712,"index")
    out = defaultdict(list)
    inspect_frames(t,tag,"S",meta,logical,43,out)
    return out


class WindowTest(unittest.TestCase):
    def test_order_and_intersection(self):
        out = sample()
        self.assertEqual(out["issues"],[])
        self.assertEqual(len(out["placement"]),112)
        self.assertEqual(len(out["links"]),28*len(LABELS))
        for f in out["frames"]:
            self.assertEqual(f["gather1_on_primary_us"],0.103)
            self.assertEqual(f["first_wait_on_primary_us"],0.044)
            self.assertEqual(f["inverse_on_primary_us"],0)
            self.assertEqual(f["inverse_on_gmm1_us"],0.158)
            self.assertEqual(f["second_tail_us"],0.002)

    def test_falsification(self):
        cases = {"no_record":"source record before task","early_join":"join1 order",
                 "no_join2":"main waits per frame","late_input":"source wait order",
                 "wrong_stream":"stream at logical slot","extra_submit":"scatter pair single queue item"}
        for fault,reason in cases.items():
            with self.subTest(fault=fault):
                issues = sample(fault)["issues"]
                self.assertTrue(any(reason in x["test"] for x in issues),issues)

    def test_paired_history_costs(self):
        out = defaultdict(list)
        for name in ("links","intervals"):
            with (Path(__file__).parent/"history"/(name+".csv")).open(encoding="utf8") as f:
                out[name] = list(csv.DictReader(f))
        account(out,True)
        self.assertEqual(len(out["window_costs"]),12)
        self.assertEqual([round(x["all_net_ms"],6) for x in out["contributions"]],[36.855524,37.365931])


if __name__=="__main__":
    unittest.main()
