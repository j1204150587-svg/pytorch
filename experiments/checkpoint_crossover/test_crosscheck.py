"""Standalone synthetic tests for crosscheck.py. No device or training imports."""
import csv
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosscheck as cc


def labels(seed):
    random = Random(seed)
    while True:
        warm = [0,1]*5
        measured = [1,0]*25
        random.shuffle(warm)
        random.shuffle(measured)
        seq = warm+measured
        counts = Counter(zip(seq[9:-1],seq[10:]))
        if len(counts)==4 and min(counts.values())==12 and max(counts.values())==13:
            return seq


def write(path,value):
    path.write_bytes(json.dumps(value,separators=(",",":")).encode())


def fixture(root,duplicate=False):
    first = labels(3)
    second = first if duplicate else labels(8)
    masks = {}
    for n,name in enumerate(cc.RUNS):
        labels_here = second if n>=6 else first
        masks[name] = [v^(n%2) for v in labels_here]
        for rank in (0,1):
            path = root/name/f"rank00{rank}"
            path.mkdir(parents=True)
            phase = dict(rank=rank,mode="phase",steps=60,skipped=0,warmup=10,records=[])
            cross = dict(run=name,rank=rank,tid=100+rank,warm=10,columns=cc.COLS,steps=[])
            prev = int(name.endswith("s"))
            for step,label in enumerate(masks[name]):
                active = label if name.endswith("x") else int(name.endswith("s"))
                # Batch has only the PREVIOUS effect. FB has a current effect
                # of +5 and previous effect of +2 (all labels use 0 minus 1).
                # Every pair has a +12 ms process intercept in the first run.
                drift = 12 if n%2==0 else 0
                batch = 100+3*(1-prev)+rank+(600 if step<10 else 0)
                forward = 30+5*(1-active)+drift
                backward = 40+2*(1-prev)
                values = dict(batch=batch,shape=1,h2d=4,zero=1,lookup=4,forward=forward,
                              backward=backward,dense_step=50,table_step=2)
                start = (step+1)*1000
                phase["records"].append(dict(begin_ns=start*10**6,end_ns=(start+sum(values.values()))*10**6,**values))
                row = dict(step=step,label=label,active=active,previous=prev,writes=28*active,visits=868*active,
                           joins=56*active,unexpected=0,fallback=0)
                prev = active
                begin_forward = start+batch+10
                for j,(m,t) in enumerate(zip(cc.MARKS,(start,start+batch,begin_forward,
                                  begin_forward+forward,begin_forward+forward+backward))):
                    ns = t*10**6
                    switches = step*5+j
                    # One low-coverage run. Preserve all rows rather than filtering.
                    running = ns*99//100 if n==0 and rank==1 else ns
                    row[m] = [ns,ns,ns//2,20+rank+(j>=1),switches,switches*2,6,ns,running,
                              ns*2,ns*4,ns//10,ns//5,t*4,t*2,ns+10]
                cross["steps"].append(row)
            write(path/"phases.json",phase)
            write(path/"cross.json",cross)
    write(root/"labels.json",masks)


def read(outputs,table):
    return list(csv.DictReader(io.StringIO(outputs[table+".csv"].decode())))


def retrieve(rows,**match):
    row, = [r for r in rows if all(r[k]==str(v) for k,v in match.items())]
    return row


class Crossover(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        fixture(cls.root)
        cls.outputs = cc.analyze(cls.root)

    def test_matched_drift_and_history(self):
        pairs = read(self.outputs,"pairs")
        for dev in (6,7):
            for pair in ("cross_12","cross_34"):
                row = retrieve(pairs,pair=pair,device=dev,metric="fb_ms")
                self.assertEqual((row["forward_n"],row["reverse_n"]),("25","25"))
                self.assertEqual(float(row["current_balanced"]),5)
                self.assertEqual(float(row["previous_balanced"]),2)
                self.assertAlmostEqual((float(row["forward"])-float(row["reverse"]))/2,12)
                self.assertAlmostEqual(float(row["run_drift"]),12)
                batch = retrieve(pairs,pair=pair,device=dev,metric="batch_ms")
                self.assertEqual(float(batch["current_balanced"]),0)
                self.assertEqual(float(batch["previous_balanced"]),3)
            for pair in ("fixed_B","fixed_S"):
                row = retrieve(pairs,pair=pair,device=dev,metric="fb_ms")
                self.assertEqual(float(row["run_drift"]),12)
                self.assertEqual(float(row["label_delta"]),0)
                self.assertEqual(row["pseudo"],"1")

    def test_full_and_partial_support(self):
        report = json.loads(self.outputs["summary.json"])
        self.assertTrue(report["diagnostic_only"])
        n = report["fully_matched_steps_per_device"]["6"]
        self.assertTrue(0<n<50)
        rows = read(self.outputs,"factorial_steps")
        self.assertEqual(sum(r["metric"]=="batch_ms" for r in rows),100)
        self.assertEqual(sum(r["metric"]=="batch_ms" and r["full_support"]=="1" for r in rows),2*n)
        self.assertFalse(any(r["current_balanced"] for r in rows if r["full_support"]=="0"))
        with TemporaryDirectory() as tmp:
            fixture(Path(tmp),duplicate=True)
            output = cc.analyze(Path(tmp))
            meta = json.loads(output["summary.json"])
            self.assertEqual(meta["fully_matched_steps_per_device"],{"6":0,"7":0})
            self.assertTrue(meta["duplicate_cross_schedule"])
            self.assertTrue(all(r["current_balanced"]=="" for r in read(output,"factorial")))

    def test_fixed_controls_and_warmup(self):
        rows = read(self.outputs,"runs")
        for rank in (0,1):
            b = retrieve(rows,run="p1b",device=6+rank,metric="batch_ms")
            self.assertEqual(float(b["mean"]),103+rank)
            self.assertEqual(float(b["label_delta"]),0)
        stats = retrieve(read(self.outputs,"sensitivity"),device=6,metric="fb_ms")
        self.assertEqual(float(stats["fixed_B_minus_S_mean"]),7)
        self.assertEqual(float(stats["current_balanced"]),5)
        self.assertEqual(float(stats["previous_balanced"]),2)
        trans = read(self.outputs,"transitions")
        self.assertEqual(retrieve(trans,run="p1s",device=7,current="active")["phi"],"")
        self.assertEqual(retrieve(trans,run="c3x",device=7,current="active")["full_support"],"1")

    def test_pmu_and_flags(self):
        summary = json.loads(self.outputs["summary.json"])
        self.assertEqual(summary["low_coverage_measured_spans"],200)
        self.assertEqual(summary["rows"]["steps"],960)
        self.assertEqual(summary["rows"]["pair_steps"],400)
        self.assertEqual(summary["rows"]["pmu"],3840)
        sample = retrieve(read(self.outputs,"pmu"),run="p1b",span="batch",step=10,device=7)
        self.assertEqual(float(sample["ipc"]),2)
        self.assertEqual(float(sample["cpu_ms"]),52)
        self.assertEqual(sample["core_changed"],"1")
        self.assertEqual(sample["involuntary"],"2")
        self.assertEqual(sample["adequate"],"0")
        for r in read(self.outputs,"pmu_runs"):
            self.assertEqual(float(r["ipc"]),2)

    def test_cli_replay_and_tampering(self):
        out = self.root/"result"
        cc.publish(self.outputs,out)
        with patch.object(sys,"argv",["crosscheck.py","--root",str(self.root),"--out",str(out),"--check"]):
            with redirect_stdout(io.StringIO()):
                cc.main()
        with self.assertRaises(ValueError):
            cc.publish(self.outputs,out)
        file = out/"pairs.csv"
        file.write_bytes(file.read_bytes().replace(b"\n",b"\r\n"))
        with self.assertRaisesRegex(ValueError,"pairs.csv"):
            cc.publish(self.outputs,out,check=True)

    def test_reject_inputs(self):
        file = self.root/"p1b/rank000/cross.json"
        original = file.read_bytes()
        for field,bad in (("writes",1),("joins",1),("fallback",1),("visits",1),("step",21),
                          ("active",1),("previous",1),("before",[0]*16)):
            with self.subTest(field=field):
                try:
                    obj = json.loads(original)
                    obj["steps"][20][field] = bad
                    write(file,obj)
                    with self.assertRaises(ValueError):
                        cc.analyze(self.root)
                finally:
                    file.write_bytes(original)
        path = self.root/"labels.json"
        original = path.read_bytes()
        try:
            obj = json.loads(original)
            obj["c2x"][55] ^= 1
            write(path,obj)
            with self.assertRaisesRegex(ValueError,"labels.json"):
                cc.analyze(self.root)
        finally:
            path.write_bytes(original)


if __name__=="__main__":
    unittest.main()
