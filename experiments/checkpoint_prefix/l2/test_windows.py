"""In-memory positive and negative cases. These are not hardware measurements."""
from collections import defaultdict
import unittest

from ingest import Ordered, Span, Trace, pairs_for, repeat_for, runs_for
from analyze import compare, gate
from costs import account, frame_costs
from windows import LABELS, MOVED, TYPES, controls, inspect_frames, policies


def sample(arm="J",fault=""):
    prefix,private = policies(arm)
    t = object.__new__(Trace)
    t.eq,t.api,t.pops,t.parents = {},{},{},{}
    t.producer_scope = {}
    t.events,t.event_keys,t.ordinal = [],[],{}
    t.functional,t.protections = {},defaultdict(list)
    t.free = Ordered([])
    ordinal = 0
    logical,meta = [],{}
    tag = dict(run="unit",device=6,step=4)
    for frame in range(28):
        base = 2000+frame*2000
        hostile = fault if frame==2 else ""
        def add(n,sid,a,b,command,share=False,event=False,visible=True):
            nonlocal ordinal
            cid = len(t.eq)+(not share)
            key = len(t.api)+1
            qtime = cid*80
            t.eq[cid] = Span(qtime,qtime+1,21,"Enqueue@"+command,cid,-1)
            t.pops[cid] = Span(qtime+2,qtime+8,22,"Dequeue@"+command,cid,-1)
            t.api[key] = Span(qtime+3+2*share,qtime+4+2*share,22,"Node@launch",key,-1)
            t.parents[key] = cid
            if not share:
                t.ordinal[cid] = ordinal
                ordinal += int(not event)
            hw = Span(base+a,base+b,sid,n,key,key)
            if event:
                if visible:
                    t.functional[cid] = Span(qtime-2,qtime+3,21,"Event::"+command.split("_")[0],-1,-1)
                t.events.append(hw)
                t.event_keys.append(cid)
            else:
                z = TYPES[len(logical)%len(LABELS)]
                meta[hw] = (n,z,"AI_CPU" if z=="ScatterElements" else "AI")
                logical.append(hw)
        def rec(sid,a,visible=True):
            add("EVENT_RECORD",sid,a,a+1,"record_event",event=True,visible=visible)
        def wait(sid,a,b):
            add("EVENT_WAIT",sid,a,b,"wait_event",event=True)
        def registration(count):
            for j in range(count):
                a = len(t.eq)*80+10+5*j
                t.protections[21].append(Span(a,a+2,21,"aten::record_stream",-1,-1))

        lane = 43 if prefix else 47
        add("Cast",47,0,10,"aclnnInplaceCopy")
        add("Cast",47,11,20,"aclnnInplaceCopy")
        if prefix and hostile!="no_prefix":
            rec(47,21 if hostile!="late_mark" else 26,visible=hostile!="wrong_publisher")
        add("aclnnSort_Sort",47,23,65,"aclnnSort")
        add("aclnnSort_Cast",47,66,70,"aclnnSort",share=hostile!="split_sort")
        if private and hostile!="no_record":
            rec(47,71)
        if prefix:
            wait(43,16,24 if hostile!="no_input_dependency" else 17)
            registration(int(hostile!="missing_input"))
        add("ZerosLike",lane,25 if prefix else 75,28 if prefix else 78,"aclnnInplaceZero")
        if prefix:
            registration(1)
        add("Fill",lane,29 if prefix else 79,32 if prefix else 82,"aclnnInplaceFillScalar")
        add("LinearIndex",lane,33 if prefix else 83,38 if prefix else 88,"aclnnScatterAdd")
        add("ScatterElementsV2",lane if hostile!="primary_missed" else 47,39 if prefix else 89,
            180 if hostile!="too_early_read" else 200,"aclnnScatterAdd",share=hostile!="extra_submit")
        add("FloorDiv",43 if hostile=="shift_div" else 47,73 if prefix else 181,100 if prefix else 210,
            "aclnnFloorDivides")
        if private:
            rec(47,101 if prefix else 211)
        add("GatherV3",47,104 if prefix else 214,135 if prefix else 245,"aclnnIndexSelect")
        if prefix:
            rec(43,181)
            if hostile!="no_join1":
                wait(47,140,183 if hostile!="no_write_dependency" else 150)
            registration(2 if hostile!="missing_output" else 1)
        add("MemSet",47,184 if prefix else 247,187 if prefix else 250,"aclnnCumsum")
        add("Cumsum",47,188 if prefix else 251,193 if prefix else 256,"aclnnCumsum",share=True)
        add("Cast",47,260,270,"cast")
        if private:
            rec(47,271)
        add("GroupedMatmul",47,280,440,"mm1")
        for j,k in enumerate(("Slice","Swish","Slice","Mul")):
            add(k,47,441+j*10,449+j*10,k)
        add("GroupedMatmul",47,510,700,"mm2")
        if private:
            wait(43,185 if prefix else 0,230 if hostile=="late_input" else 205)
            registration(1)
            add("Range",43,210,225,"aclnnArange")
            add("ScatterElements",47 if hostile=="wrong_stream" else 43,227,385,"aclnnInplaceScatter")
            rec(43,386 if hostile!="late_join" else 709)
            if hostile!="no_join2":
                wait(47,700,701)
            registration(2)
            rec(47,701,visible=False)
            add("GatherV3",47,702,712,"aclnnIndexSelect")
        else:
            add("Range",47,701,716,"aclnnArange")
            add("ScatterElements",47,717,800,"aclnnInplaceScatter")
            add("GatherV3",47,802,812,"aclnnIndexSelect")
    out = defaultdict(list)
    inspect_frames(t,tag,arm,meta,logical,43 if arm!="B" else None,out)
    return out,dict(zip(LABELS,logical))


class WindowTest(unittest.TestCase):
    def test_order_and_intersection(self):
        for arm in "BFPJ":
            with self.subTest(arm=arm):
                prefix,private = policies(arm)
                out,k = sample(arm)
                self.assertEqual(out["issues"],[])
                self.assertEqual(len(out["placement"]),28*len(MOVED[arm]))
                self.assertEqual(len(out["coverage"]),28*int(arm!="B"))
                self.assertEqual(len(out["links"]),28*len(LABELS))
                self.assertEqual(len(out["registrations"]),28*(prefix*4+private*3))
                self.assertEqual(len(out["edges"]),28*(prefix*2+private*2))
                self.assertEqual(len(out["events"]),28*(sum(controls(arm))+private))
                cost = frame_costs(k)
                self.assertEqual(cost["first"],173 if prefix else 236)
                self.assertEqual(cost["first_overlap"],(3+3+5+26+4+27+31) if prefix else 0)
                self.assertEqual(cost["second"],2 if private else 102)
                for f in out["frames"]:
                    self.assertEqual(f["gather1_on_primary_us"],.031 if prefix else 0)
                    self.assertEqual(f["first_wait_on_primary_us"],.04 if prefix else 0)
                    self.assertEqual(f["inverse_on_primary_us"],0)
                    self.assertEqual(f["inverse_on_gmm1_us"],.105 if private else 0)
                    self.assertEqual(f["second_tail_us"],.002 if private else .102)
                    self.assertEqual(round(f["early_overlap_us"]*1e3),cost["first_overlap"])
                self.assertTrue(all(x["other_records"]==int(private) for x in out["coverage"]))

    def test_falsification(self):
        cases = {"no_prefix":"prefix_mark expected event slot","no_record":"sort_record expected event slot",
                 "wrong_publisher":"all explicit events","no_input_dependency":"prefix_source device",
                 "no_join1":"all waits in window","no_join2":"all waits in window",
                 "no_write_dependency":"prefix_result device","missing_input":"prefix_float record_stream",
                 "missing_output":"prefix_outputs record_stream","split_sort":"sort pair single queue item",
                 "late_mark":"prefix_mark stream order","too_early_read":"ready ScatterElementsV2 to MemSet",
                 "late_input":"inverse_source device","late_join":"inverse_result device",
                 "primary_missed":"stream at logical slot","shift_div":"stream at logical slot",
                 "wrong_stream":"stream at logical slot","extra_submit":"scatter pair single queue item"}
        for fault,reason in cases.items():
            with self.subTest(fault=fault):
                issues = sample("J",fault)[0]["issues"]
                self.assertTrue(any(reason in x["test"] for x in issues),issues)

    def test_pairs(self):
        for arm,labels in (("bf",("db","df","d2f","d2b")),("pj",("dp","dj","d2j","d2p")),
                           ("bj",("db","dj","d2j","d2b"))):
            self.assertEqual(runs_for(arm),labels)
            self.assertEqual(pairs_for(arm)[1],(labels[-1],labels[-2],arm[::-1].upper()))
            self.assertEqual(repeat_for(arm)[0][:2],(labels[0],labels[3]))

    def test_double_order_accounting(self):
        samples = {a:sample(a)[0] for a in "BFPJ"}
        for pair in ("bf","pj","bj"):
            with self.subTest(pair=pair):
                out = defaultdict(list)
                for run in runs_for(pair):
                    template = samples[run[-1].upper()]
                    for device in (6,7):
                        for step in (4,5,6):
                            for name in ("links","intervals"):
                                out[name].extend(dict(r,run=run,device=device,step=step)
                                                 for r in template[name])
                account(out,pairs_for(pair))
                self.assertEqual(len(out["window_costs"]),24)
                self.assertEqual(len(out["contributions"]),4)
                for r in out["contributions"]:
                    self.assertEqual(round(r["first_net_ms"]*1e6),28*63)
                    self.assertEqual(round(r["second_net_ms"]*1e6),28*100 if pair=="bj" else 0)

    def test_gate(self):
        good = dict(saved_early_ms=.001,saved_union_ms=7.60001,prefix_sort_frames=0)
        self.assertTrue(gate([good]*4,True)["device_gate_pass"])
        self.assertFalse(gate([good]*4,False)["device_gate_pass"])
        self.assertFalse(gate([good]*3,True)["device_gate_pass"])
        for change in (dict(saved_early_ms=0),dict(saved_union_ms=7.6)):
            self.assertFalse(gate([good]*3+[dict(good,**change)],True)["device_gate_pass"])

    def test_arm_comparison(self):
        fields = ("enqueue","non_event","hostargs","handle","copies","destroy","wait_api","record_api",
                  "event_wait","event_record","nodes","physical_without_profile",
                  "physical_without_events_or_profile","waits_without_visible_task")
        for fault in ("","service","comm","logical","replay","noncompute","extended_acl","acl",
                      "event_count","extra_physical"):
            with self.subTest(fault=fault):
                seq,merged,out = {},{},defaultdict(list)
                for name,p in (("db",False),("df",True)):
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
                compare("db","df","BF",6,seq,merged,out,False)
                self.assertEqual(bool(out["issues"]),bool(fault))


if __name__ == "__main__":
    unittest.main()
