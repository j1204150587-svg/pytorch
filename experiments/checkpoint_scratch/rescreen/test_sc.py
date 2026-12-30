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

import diag_level0_sc as diag
import paired_sc as dispatch
import paired_summary_sc as reducer


def write_csv(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


class Campaign(unittest.TestCase):
    def setUp(self):
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        folder = cleanup.enter_context(tempfile.TemporaryDirectory())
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
                    bad = i==1 and j==39 and self.case=="host" and n.startswith("s1_bs_1_2_s")
                    f.write(f"{n},{i},{i+41},{stamp},1,{50*bad},{1048576*bad},R\n")

    def read_leg(self,c,root,n,k,variant,mode,refs):
        self.assertEqual(variant,"sc"+k)
        ms = 4000 if k=="a" else 3800
        if k=="s":
            ms = 3785 if self.case=="noise" else 3750
        if n.startswith(("ns_","bs_")) and n.endswith("_2_"+k):
            ms *= 1.003 if k=="a" else 1.006
        row = dict(leg=n,arm=k,mode=mode,ms=ms,sps=2048000/ms,start="",end="")
        phase,steps = [],[]
        for dev in (6,7):
            if mode=="phase":
                vals = {f:1 for f in reducer.PHASES}
                vals["batch"] = 165
                if n.startswith(("nf_","bf_")) and n.endswith("_2_"+k):
                    vals["batch"] += 3 if k=="a" else 1
                if (self.case=="reverse" or self.case=="reverse_direct" and "_direct_" in n) and dev==7 and k=="s":
                    vals["batch"] += 10 if n.startswith("f1_") else -5
                phase.append(dict(run=n,arm=k,device=dev,**vals))
            if mode=="profile":
                for step in [4,5,6]:
                    steps.append(dict(run=n,arm=k,device=dev,step=step,free_ms=95 if dev==7 and k=="s" and self.case=="free" else step,
                                      stage_ms=100+step,computing_ms=75,nonoverlap_ms=25))
        return row,phase,steps

    def run_formal(self,group):
        arms = reducer.GROUPS[group]
        for stage in ("aa","steady","all","all"):
            dispatch.dispatch(group,arms,reducer.audit_name(arms),stage,2)
        return read_csv(f"paired_{group}_summary.csv")[0]

    def test_direct_and_increments(self):
        for arms,count in (("bs",24),("direct",20)):
            with self.subTest(arms=arms):
                self.calls.clear()
                row = self.run_formal(arms)
                self.assertEqual(row["pair"],"->".join(reducer.GROUPS[arms]))
                self.assertEqual(len(set(self.calls)),count)
                self.assertEqual(len(self.calls),count)
                self.assertEqual(row["all_off_reference"],str(arms=="direct"))
                self.assertAlmostEqual(float(row["threshold_pct"]),.3 if arms=="direct" else .6)
                levels = read_csv(f"paired_{arms}_levels.csv")
                self.assertEqual(len(levels),4)
                for r in levels:
                    self.assertAlmostEqual(float(r["free_pct"]),100*30/630)
                self.assertEqual(len(read_csv(f"paired_{arms}_health.csv")),2*(count-4))
                with self.assertRaises(ValueError):
                    diag.dispatch(Path("."),arms)

    def test_noise_stops_before_phase(self):
        self.case = "noise"
        self.assertEqual(self.run_formal("bs")["verdict"],"timing_unconfirmed")
        self.assertEqual(len(self.calls),16)
        with self.assertRaises(ValueError):
            diag.dispatch(Path("."),"bs")

    def test_single_direction_contamination(self):
        self.case = "reverse"
        row = self.run_formal("bs")
        self.assertEqual(row["verdict"],"input_confounded")
        self.assertEqual(row["direction_review"],"device7_reverse")
        self.assertEqual(len(self.calls),20)
        source = {p:p.read_bytes() for p in Path(".").glob("paired_bs*")}
        for _ in range(2):
            diag.dispatch(Path("."),"bs")
        self.assertEqual(len(self.calls),24)
        self.assertEqual(len(read_csv("diag_bs_level0_steps.csv")),24)
        self.assertEqual(len(read_csv("diag_bs_level0_levels.csv")),4)
        self.assertEqual(source,{p:p.read_bytes() for p in Path(".").glob("paired_bs*")})

    def test_host_contamination_retries_whole_pair(self):
        self.case = "host"
        self.run_formal("bs")
        self.assertEqual(len(self.calls),26)
        bad, = read_csv("paired_bs_excluded.csv")
        self.assertEqual(bad["block"],"steady1")
        self.assertIn("host interference",bad["reason"])
        self.assertEqual(len(bad["legs"].split()),2)
        state = reducer.load(Path("paired_bs.json"))
        self.assertEqual(state["blocks"]["steady1"]["trial"],2)
        for file in Path(".").glob("*/rank*/metrics.json"):
            os.utime(file,(1000,1000))
        result,_ = reducer.summarize(Path("."),state)
        self.assertEqual(len(result["health"]),40)
        self.assertTrue(all(x["end_mtime"]==1800000000 for x in result["health"]))
        reducer.compare_csv(Path("."),"bs",result)
        Path("paired_bs_summary.csv").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            reducer.compare_csv(Path("."),"bs",result)


    def test_direct_diagnostic(self):
        self.run_formal("bs")
        self.case = "reverse_direct"
        self.calls.clear()
        row = self.run_formal("direct")
        self.assertEqual(row["verdict"],"input_confounded")
        self.assertEqual(len(self.calls),16)
        diag.dispatch(Path("."),"direct")
        self.assertEqual(len(self.calls),20)
        self.assertEqual(len(read_csv("diag_direct_level0_steps.csv")),24)
        self.assertFalse(Path("paired_direct_eight.csv").exists())

    def test_failed_bs_blocks_direct(self):
        self.case = "noise"
        self.run_formal("bs")
        with self.assertRaises(ValueError):
            self.run_formal("direct")
        self.assertEqual(len(self.calls),16)

    def test_one_card_free_limit(self):
        self.case = "free"
        row = self.run_formal("bs")
        self.assertEqual(row["verdict"],"free_limit_failed")
        self.assertEqual(row["free_limit"],"False")
        levels = read_csv("paired_bs_levels.csv")
        self.assertEqual(len([x for x in levels if float(x["free_pct"])>70]),1)

    def test_retry_consumption_and_order(self):
        self.case = "host"
        self.run_formal("bs")
        v = reducer.load(Path("paired_bs.json"))
        v["attempts"] = [x for x in v["attempts"] if x["status"]!="excluded"]
        with self.assertRaises(ValueError):
            reducer.summarize(Path("."),v)
        v = reducer.load(Path("paired_bs.json"))
        v["blocks"]["steady2"]["order"] = "bs"
        with self.assertRaises(ValueError):
            reducer.summarize(Path("."),v)

    def test_stop_before_new_leg(self):
        Path("STOP").touch()
        with self.assertRaises(ValueError):
            self.run_formal("bs")
        self.assertEqual(self.calls,[])

    def test_bad_timing_directions(self):
        self.run_formal("bs")
        state = reducer.load(Path("paired_bs.json"))
        rows, baseline = reducer.summarize(Path("."),state)
        blocks = {k:v for k,v in state["blocks"].items() if not k.startswith(("phase1","phase2","profile"))}
        for row in rows["legs"]:
            if row["arm"]=="s":
                row["sps"] = 2048000/(3700 if row["block"] in ("steady1","steady3") else 3820)
        for key in ("summary","pairs","attribution","levels","eight","control_batch"):
            rows[key].clear()
        reducer.reduce_rows("bs",blocks,rows,baseline)
        row, = rows["summary"]
        self.assertTrue(row["gain"]>row["threshold_pct"])
        self.assertFalse(row["timing"])

    def test_control_drift(self):
        self.assertIn("control drift", reducer.assess("steady_bb","steady",[dict(ms=100),dict(ms=103)],{}))
        refs = {("phase","a"):[dict(ms=100),dict(ms=100)]}
        self.assertIn("control drift",reducer.assess("phase1","phase",[dict(arm="a",ms=97),dict(arm="s",ms=97)],refs))
        self.assertIsNone(reducer.assess("phase2","phase",[dict(arm="a",ms=99),dict(arm="s",ms=72)],refs))

    def test_interruption_resume(self):
        dispatch.dispatch("bs","bs","audit_scratch.json","aa",2)
        path = Path("paired_bs.json")
        state = reducer.load(path)
        state["attempts"].append(dict(block="steady1",trial=1,order="bs",status="running",
                                      names=reducer.leg_names("bs","steady1",1,"bs")))
        dispatch.save(path,state)
        self.run_formal("bs")
        bad, = read_csv("paired_bs_excluded.csv")
        self.assertEqual(bad["reason"], "previous process interrupted")
        self.assertEqual(reducer.load(path)["blocks"]["steady1"]["trial"],2)

    def test_reject_screen_drift(self):
        for f in ("guard", "audit", "sample", "short"):
            Path(f+".status").write_text("0")
        for k in "bs":
            Path(f"g{k}.log").write_text("".join(f"SCRATCH_GUARD_OK rank={i} enabled={int(k=='s')}\n" for i in (0,1)))
        gate = dict(inputs=24,frames=672,structural_pass=True,issue_count=0,self_test=False,
                    bs_sb_kernel_union_shorter=True,
                    pairs=[dict(order=o,device=d,saved_union_ms=.1) for o in ("BS","SB") for d in (6,7)],
                    sources=[dict(manifest_sha256="e"*64,archive_sha256="a"*64)])
        dest = Path("refs/screen_level2.json")
        dest.parent.mkdir()
        dispatch.save(dest,gate)
        Path("sample.out").write_text("e"*64+"  refs/traces.sha256\n"+"a"*64+"  preview.tgz\n")
        for n in ("s1b","s1s","s2s","s2b"):
            for rank in ("rank000","rank001"):
                p=Path(n)/rank
                p.mkdir(parents=True)
                dispatch.save(p/"metrics.json",dict(synchronized_seconds=38 if n.endswith("b") else 37))
        Path("rescreen").mkdir(exist_ok=True)
        write_csv(Path("rescreen/selected.csv"),[dict(order=o,prefix="s1" if o=="BS" else "s2",accepted=1,b_ms=3800,s_ms=3700,gain_pct=100*(3800/3700-1))
                                               for o in ("BS","SB")])
        reducer.check_screen(Path("."))
        gate["pairs"][2]["saved_union_ms"]=0
        dispatch.save(dest,gate)
        with self.assertRaises(ValueError):
            reducer.check_screen(Path("."))
        gate["pairs"][2]["saved_union_ms"]=.1
        dispatch.save(dest,gate)
        Path("sample.out").write_text("wrong digest")
        with self.assertRaises(ValueError):
            reducer.check_screen(Path("."))


if __name__=="__main__":
    unittest.main()
