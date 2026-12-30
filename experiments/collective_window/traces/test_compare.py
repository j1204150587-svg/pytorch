"""Tiny in-memory traces for guard tests. These do not represent measurements."""
import unittest
from compare import AG, EVENT_API, SYNC, WRITE, Span, aten_diagnostics, compare, window


def fixture():
    # All clocks are model coordinates. Side enters its wait before Cast ends.
    def span(a,b,tid,name,conn):
        return Span(a,b,tid,name,conn,conn)
    def enq(i,name):
        return span(i*10,i*10+5,101,"Enqueue@"+name,i)
    def deq(q):
        return span(300+q.conn*10,310+q.conn*10,102,q.name.replace("Enqueue","Dequeue"),q.conn)
    def launch(q,name):
        return span(301+q.conn*10,309+q.conn*10,102,name,q.conn)
    qnames=["record_event","wait_event","HcclAllGather","wait_event","aclnnInplaceZero",
            "record_event","wait_event","aclnnInplaceZero","record_event","wait_event","other"]
    queue=[enq(i,name) for i,name in enumerate(qnames,1)]
    agq=queue[2]
    assert agq.name==AG
    ag=span(1100,1700,5,"hcom_allGather",3)
    cast=span(900,1000,47,"original_CastAiCore_Cast",40)
    one=span(1050,1250,42,WRITE,5)
    two=span(1260,1400,42,WRITE,8)
    group=[span(800,900,47,"ApplyAdamW1",39),cast,one,two,span(1750,1800,47,"next",50)]
    meta={x:(WRITE,"ZerosLike","AI_VECTOR_CORE","40","0",'"3009491280"',"FLOAT","ND",
             '"3009491280"',"FLOAT","ND") for x in (one,two)}
    t=dict(queue=queue,positions={q.conn:j for j,q in enumerate(queue)},
           by_id={q.conn:q for q in queue},dequeue={q.conn:deq(q) for q in queue},
           launch={q.conn:launch(q,"Node@launch") for q in queue if q.conn in (3,5,8)},
           sync=[span(108,1710,101,SYNC,60)],
           zeros=[span(48,58,101,"aten::zero_",-1),span(78,88,101,"aten::zero_",-1)],
           events=[span(1000,1002,47,"EVENT_RECORD",1),span(620,1003,42,"EVENT_WAIT",2),
                   span(1010,1701,47,"EVENT_WAIT",4),span(1250,1251,42,"EVENT_RECORD",6),
                   span(1702,1703,47,"EVENT_WAIT",7),span(1400,1401,42,"EVENT_RECORD",9),
                   span(1704,1705,47,"EVENT_WAIT",10)],
           event_api={q.conn:launch(q,EVENT_API[int(q.name.endswith("wait_event"))])
                      for q in queue if q.name.endswith("_event")})
    scope=span(29,39,101,"c10d::_allgather_base_",-1)
    return [t,dict(run="toy",device=6,step=5),group,meta,ag,agq,scope,False]


class TestWindow(unittest.TestCase):
    def test_partial_overlap(self):
        row,events,writes,index=window(*fixture())
        self.assertEqual((len(events),len(writes),index),(7,2,2))
        self.assertEqual(row["main_joins"],2)
        self.assertEqual(row["w1_overlap_ms"],150/1e6)
        self.assertEqual(row["w2_overlap_ms"],140/1e6)
        self.assertEqual(row["start_to_completion_ms"],700/1e6)
        self.assertEqual(row["start_to_fenced_ms"],705/1e6)

    def test_every_event_required(self):
        for i in range(7):
            case=fixture()
            case[0]["events"].pop(i)
            with self.subTest(i=i),self.assertRaises(ValueError):
                window(*case)

    def test_wrong_link_or_dependency(self):
        for i in (1,2,4,6,7,9,10):
            case=fixture()
            e=case[0]["event_api"][i]
            case[0]["event_api"][i]=e._replace(tid=103)
            with self.subTest(i=i),self.assertRaises(ValueError):
                window(*case)
        for index,begin,end in ((1,700,900),(2,1010,1600),(3,1200,1201),(5,1300,1301)):
            case=fixture()
            e=case[0]["events"][index]
            case[0]["events"][index]=e._replace(a=begin,b=end)
            with self.subTest(index=index),self.assertRaises(ValueError):
                window(*case)


def records(candidate=True):
    row=window(*fixture())[0]
    row["start_to_completion_ms"]=72 if candidate else 88
    row["kernel_union_ms"]=3400
    if not candidate:
        row.update(main_joins=0,w1_overlap_ms=0,w2_overlap_ms=0)
    return dict(frames=[dict(row) for _ in range(3)],
                summary=dict(run="test",device=6,enqueue=0,event_record=0,event_wait=0,raw_stream_sha="test",
                             diagnostic_aten_sha="test"),
                seq={k:["a","b"] for k in ("aten","acl","comm","non_event","filtered","logical")})


class TestChecks(unittest.TestCase):
    def test_aten_diagnostic_only(self):
        t=dict(aten=[Span(10,100,33,"aten::zero_",0),Span(12,16,33,"aten::record_stream",0),
                     Span(20,90,33,"aten::zero_",0),Span(101,110,33,"aten::zero_",0)],
               queue=[Span(22,26,33,"Enqueue@X",1)])
        self.assertEqual(aten_diagnostics(t),(["aten::zero_"]*2,{"aten::zero_":1},1))
        t["queue"].append(Span(92,97,33,"Enqueue@Extra",2))
        self.assertEqual(aten_diagnostics(t),([x.name for x in t["aten"]],{},0))

    def test_sequences(self):
        left=records(False)
        self.assertTrue(compare(left,records(),False)[0]["pass"])
        for k in left["seq"]:
            right=records()
            right["seq"][k].reverse()
            row,diffs=compare(left,right,False)
            with self.subTest(k=k):
                self.assertFalse(row["pass"])
                self.assertEqual(diffs[0]["sequence"],k)

    def test_window_overlap_and_no_double_count(self):
        for key,value in (("w1_overlap_ms",0),("w2_overlap_ms",0),("main_joins",1),
                          ("start_to_completion_ms",81)):
            right=records()
            for x in right["frames"]:
                x[key]=value
            self.assertFalse(compare(records(False),right,False)[0]["pass"],key)


if __name__=="__main__":
    unittest.main()

