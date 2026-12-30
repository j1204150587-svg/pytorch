"""Offline, synthetic scheduling and health regression tests. No device access."""
from contextlib import redirect_stdout, ExitStack
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import diag_level0_dm as diag
import paired_dm as dispatch
import paired_summary_dm as reducer


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


class Campaign(unittest.TestCase):
    def setUp(self):
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        folder = cleanup.enter_context(tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent))
        cleanup.callback(os.chdir,Path.cwd())
        os.chdir(folder)
        cleanup.enter_context(redirect_stdout(StringIO()))
        self.calls = []
        self.case = "normal"
        for m in (diag,dispatch,reducer):
            cleanup.enter_context(patch.object(m,"pin_files",lambda *args:{}))
            cleanup.enter_context(patch.object(m,"load_compare",lambda *args:SimpleNamespace(write_csv=write_csv)))
            cleanup.enter_context(patch.object(m,"read_leg",self.read_leg))
        for m in (diag,dispatch):
            cleanup.enter_context(patch.object(m,"verify_live",lambda root:None))
            cleanup.enter_context(patch.object(m,"run_leg",self.launch))
        cleanup.enter_context(patch.object(dispatch.time,"sleep",lambda _:None))
        Path("health.csv").write_text("run,worker,pid,local_time,kernel_ticks,major_faults,io_read,state\n")

    def launch(self,c,n,v,mode):
        self.calls.append((n,v,mode))
        if mode=="profile":
            return
        moment = 1800000000
        with Path("health.csv").open("a") as f:
            for i in (0,1):
                metrics = Path(n)/f"rank00{i}"/"metrics.json"
                metrics.parent.mkdir(parents=True)
                metrics.write_text(json.dumps({"synchronized_seconds":200}))
                os.utime(metrics,(moment,moment))
                for j in range(1,40):
                    stamp = datetime.fromtimestamp(moment-200+5*j,timezone.utc).strftime("%Y-%m-%dT%H:%M:%S%z")
                    bad = i==1 and j==39 and self.case=="host" and n.startswith("s1_be_1_2_e")
                    f.write(f"{n},{i},{i+41},{stamp},1,{50*bad},{1048576*bad},R\n")

    def read_leg(self,c,root,n,k,variant,mode,refs):
        self.assertEqual(variant,"dm"+k)
        ms = 4000 if k=="a" else 3800
        if k=="e":
            ms = 3785 if self.case=="noise" else 3750
        if n.startswith(("ns_","bs_","cs_")) and n.endswith("_2_"+k):
            ms *= 1.003 if k=="a" else 1.006
        row = dict(leg=n,arm=k,mode=mode,ms=ms,sps=2048000/ms,start="",end="")
        phase,steps = [],[]
        for dev in (6,7):
            if mode=="phase":
                vals = {f:1 for f in reducer.PHASES}
                vals["batch"] = 165
                if n.startswith(("nf_","bf_","cf_")) and n.endswith("_2_"+k):
                    vals["batch"] += 3 if k=="a" else 1
                if self.case=="reverse" and dev==7 and k=="e":
                    vals["batch"] += 10 if n.startswith("f1_") else -5
                phase.append(dict(run=n,arm=k,device=dev,**vals))
            if mode=="profile":
                for step in [4,5,6]:
                    steps.append(dict(run=n,arm=k,device=dev,step=step,free_ms=step,
                                      stage_ms=100+step,computing_ms=75,nonoverlap_ms=25))
        return row,phase,steps

    def run_formal(self,arms):
        for stage in ("aa","steady","all","all"):
            dispatch.dispatch(arms,arms,"validation_first/ov_audit.json",stage,2)
        return read_csv(f"paired_{arms}_summary.csv")[0]

    def test_direct_and_increments(self):
        for arms,count in (("be",24),("ce",24),("ae",20)):
            with self.subTest(arms=arms):
                self.calls.clear()
                row = self.run_formal(arms)
                self.assertEqual(row["pair"],"->".join(arms))
                self.assertEqual(len(set(self.calls)),count)
                self.assertEqual(len(self.calls),count)
                self.assertEqual(row["all_off_reference"],str(arms=="ae"))
                self.assertAlmostEqual(float(row["threshold_pct"]),.3 if arms=="ae" else .6)
                levels = read_csv(f"paired_{arms}_levels.csv")
                self.assertEqual(len(levels),4)
                for r in levels:
                    self.assertAlmostEqual(float(r["free_pct"]),100*30/630)
                self.assertEqual(len(read_csv(f"paired_{arms}_health.csv")),2*(count-4))
                with self.assertRaises(ValueError):
                    diag.dispatch(Path("."),arms)

    def test_noise_stops_before_phase(self):
        self.case = "noise"
        self.assertEqual(self.run_formal("ce")["verdict"],"timing_unconfirmed")
        self.assertEqual(len(self.calls),16)
        with self.assertRaises(ValueError):
            diag.dispatch(Path("."),"ce")

    def test_single_direction_contamination(self):
        self.case = "reverse"
        for arms,count in (("be",20),("ce",20),("ae",16)):
            with self.subTest(arms=arms):
                self.calls.clear()
                row = self.run_formal(arms)
                self.assertEqual(row["verdict"],"input_confounded")
                self.assertEqual(row["direction_review"],"device7_reverse")
                self.assertEqual(len(self.calls),count)
                source = {p:p.read_bytes() for p in Path(".").glob(f"paired_{arms}*")}
                for _ in range(2):
                    diag.dispatch(Path("."),arms)
                self.assertEqual(len(self.calls),count+4)
                self.assertEqual(len(read_csv(f"diag_{arms}_level0_steps.csv")),24)
                self.assertEqual(len(read_csv(f"diag_{arms}_level0_levels.csv")),4)
                self.assertEqual(source,{p:p.read_bytes() for p in Path(".").glob(f"paired_{arms}*")})

    def test_host_contamination_retries_whole_pair(self):
        self.case = "host"
        self.run_formal("be")
        self.assertEqual(len(self.calls),26)
        bad, = read_csv("paired_be_excluded.csv")
        self.assertEqual(bad["block"],"steady1")
        self.assertIn("host interference",bad["reason"])
        self.assertEqual(len(bad["legs"].split()),2)
        state = reducer.load(Path("paired_be.json"))
        self.assertEqual(state["blocks"]["steady1"]["trial"],2)
        for file in Path(".").glob("*/rank*/metrics.json"):
            os.utime(file,(1000,1000))
        result,_ = reducer.summarize(Path("."),state)
        self.assertEqual(len(result["health"]),40)
        self.assertTrue(all(x["end_mtime"]==1800000000 for x in result["health"]))


if __name__=="__main__":
    unittest.main()
