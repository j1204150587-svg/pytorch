"""Small synthetic event tests. No device, input traces or training workload needed."""
from collections import defaultdict
from types import SimpleNamespace
import unittest

from ingest import Span
from timeline import MAIN, REC, WAI, HOST_REC, HOST_WAIT, checkpoints, intervals


def exercise(bug=None):
    t = SimpleNamespace(ordinal={},parents={},hw={},csv={},by_q=defaultdict(list))
    tag = dict(run="fixture",device=6,step=4)
    tables = defaultdict(list)
    slots, markers, frames = defaultdict(list), {}, []
    t.between = lambda a,b: markers.get((a,b),[])
    sid = 43
    n = 0

    def item(start, stop, lane, kind, slot, visible=True):
        nonlocal n
        n += 1
        value = Span(start,stop,lane,kind,n,n)
        t.ordinal[n] = slot
        t.parents[n] = n
        t.hw[value] = (kind,"AI_VECTOR_CORE")
        if kind in (REC,WAI):
            slots[4,slot].append(value._replace(n=HOST_REC if kind==REC else HOST_WAIT))
            if visible:
                t.by_q[n].append(value)
        else:
            t.csv[value]=value
        return value

    # Queue traversal visits replay j, its join, then main j. Device execution
    # overlaps main j and replay j+1. The extra wait occurs only on the latter.
    for j in range(28):
        base=10000*(j+1)
        pos=1000*j
        item(base-10000,base-10000,MAIN,REC,pos)
        item(base-9999,base-9998,sid,WAI,pos,visible=j==0)
        if j and not (bug=="missing" and j==3):
            stop=base-9949 if bug!="premature" or j!=3 else base-9955
            item(base-9997,stop,MAIN if bug=="lane" and j==3 else sid,WAI,pos)
        start=base-9948
        r=[item(start+10*i,start+10*i+8,sid,"replay",pos+i) for i in range(96)]
        item(start+960,start+961,sid,REC,pos+96)
        item(base-5,base-4,MAIN,WAI,pos+96)
        m=[]
        for i in range(173):
            if i==5:
                event=item(base+48,base+49,MAIN,REC,pos+96+i)
            m.append(item(base+10*i,base+10*i+8,MAIN,"main",pos+96+i))
        offset=6 if bug=="marker" and j==3 else 4
        markers[m[offset],m[offset+1]]=[event]
        frames.append((m,r))
    ignored, joins, waits, marks = checkpoints(t,tag,frames,slots,True,tables)
    stats=intervals(t,tag,frames,joins,waits,marks,tables)
    return len(ignored),stats["transitions"],[x["test"] for x in tables["issues"]]


class EntryTests(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(exercise(),(55,27,[]))

    def test_missing_wait(self):
        self.assertIn("entry queue",exercise("missing")[2])

    def test_wrong_stream(self):
        self.assertIn("entry lanes",exercise("lane")[2])

    def test_wrong_record_slot(self):
        self.assertIn("new marker lane and placement",exercise("marker")[2])

    def test_premature_resume(self):
        self.assertIn("wait follows marker and precedes replay",exercise("premature")[2])


if __name__=="__main__":
    unittest.main()
