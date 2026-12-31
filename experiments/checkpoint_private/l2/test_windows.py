"""In-memory event-order fixtures. These are never experiment records."""
from collections import defaultdict
import unittest

from ingest import Ordered, Span, Trace
from analyze import compare
from windows import LABELS, TYPES, inspect_frames


def sample(fault=""):
    t = object.__new__(Trace)
    t.eq,t.api,t.pops,t.parents = {},{},{},{}
    t.producer_scope = {}
    t.events,t.event_keys,t.ordinal = [],[],{}
    t.free = Ordered([])
    ordinal = 0
    logical,meta = [],{}
    tag = dict(run="unit",device=6,step=4)
    for frame in range(28):
        base = 2000+frame*2000
        hostile = fault if frame==2 else ""
        def add(n,sid,a,b,command,share=False,event=False):
            nonlocal ordinal
            cid = len(t.eq)+(not share)
            key = len(t.api)+1
            qtime = cid*10
            t.eq[cid] = Span(qtime,qtime+1,21,"Enqueue@"+command,cid,-1)
            t.pops[cid] = Span(qtime+2,qtime+8,22,"Dequeue@"+command,cid,-1)
            t.api[key] = Span(qtime+3+2*share,qtime+4+2*share,22,"Node@launch",key,-1)
            t.parents[key] = cid
            if not share:
                t.ordinal[cid] = ordinal
                ordinal += int(not event)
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
        if hostile!="no_record":
            rec(47,10)
        add("ZerosLike",47,12,14,"zero")
        add("Fill",47,15,20,"fill")
        add("LinearIndex",47,24,28,"aclnnScatterAdd")
        add("ScatterElementsV2",47,29,60,"aclnnScatterAdd",share=hostile!="extra_submit")
        add("FloorDiv",43 if hostile=="shift_div" else 47,61,90,"div")
        rec(47,91)
        add("GatherV3",47,94,155,"index")
        add("MemSet",47,204,207,"aclnnCumsum")
        add("Cumsum",47,208,213,"aclnnCumsum",share=True)
        add("Cast",47,214,218,"cast")
        rec(47,218)
        add("GroupedMatmul",47,220,440,"mm1")
        for j,k in enumerate(("Slice","Swish","Slice","Mul")):
            add(k,47,441+j*10,449+j*10,k)
        add("GroupedMatmul",47,500,700,"mm2")
        wait(43,0,230 if hostile=="late_input" else 205)
        add("Range",43,210,225,"range")
        add("ScatterElements",47 if hostile=="wrong_stream" else 43,227,385,"inverse")
        rec(43,386 if hostile!="late_join" else 709)
        if hostile!="no_join2":
            wait(47,700,701)
        rec(47,701)
        add("GatherV3",47,702,712,"index")
    out = defaultdict(list)
    inspect_frames(t,tag,"P",meta,logical,43,out)
    return out


class WindowTest(unittest.TestCase):
    def test_order_and_intersection(self):
        out = sample()
        self.assertEqual(out["issues"],[])
        self.assertEqual(len(out["placement"]),56)
        self.assertEqual(len(out["coverage"]),28)
        self.assertEqual(len(out["links"]),28*len(LABELS))
        for f in out["frames"]:
            self.assertEqual(f["gather1_on_primary_us"],0)
            self.assertEqual(f["first_wait_on_primary_us"],0)
            self.assertEqual(f["inverse_on_primary_us"],0)
            self.assertEqual(f["inverse_on_gmm1_us"],0.158)
            self.assertEqual(f["second_tail_us"],0.002)
        self.assertTrue(all(x["other_records"]==1 for x in out["coverage"]))

    def test_falsification(self):
        cases = {"no_record":"sort_record expected event slot",
                 "no_join2":"all waits in window","late_input":"input producer to side",
                 "late_join":"private write to main consumer","shift_div":"stream at logical slot",
                 "wrong_stream":"stream at logical slot","extra_submit":"scatter pair single queue item"}
        for fault,reason in cases.items():
            with self.subTest(fault=fault):
                issues = sample(fault)["issues"]
                self.assertTrue(any(reason in x["test"] for x in issues),issues)

    def test_arm_comparison(self):
        fields = ("enqueue","non_event","hostargs","handle","copies","destroy","wait_api","record_api",
                  "event_wait","event_record","nodes","physical_without_profile",
                  "physical_without_events_or_profile","waits_without_visible_task")
        for fault in ("","service","comm","logical","replay","noncompute","extended_acl","acl",
                      "event_count","extra_physical"):
            with self.subTest(fault=fault):
                seq,merged,out = {},{},defaultdict(list)
                for name,p in (("db",False),("dp",True)):
                    seq[name,6] = {k:[1] for k in ("queue","aten","raw_queue","service","comm","logical",
                                                    "replay","noncompute","extended_acl","acl")}
                    if p and fault in seq[name,6]:
                        seq[name,6][fault].append(2)
                    for step in (4,5,6):
                        c=dict.fromkeys(fields,10)
                        if p:
                            c.update(wait_api=66,event_wait=66,record_api=122,event_record=122,
                                     enqueue=178,physical_without_profile=178)
                            if fault=="event_count":
                                c["event_wait"] -= 1
                            if fault=="extra_physical":
                                c["physical_without_profile"] += 1
                        out["counts"].append(dict(run=name,device=6,step=step,**c))
                    out["submitted"].append(dict(run=name,device=6,comm=19,kernels=300,
                                                  physical=c["physical_without_profile"],**c))
                compare("db","dp","BP",6,seq,merged,out,False)
                self.assertEqual(bool(out["issues"]),bool(fault))


if __name__ == "__main__":
    unittest.main()
