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

import diag_level0_os as diag
import paired_os as dispatch
import paired_summary_os as reducer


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
                    bad = i==1 and j==39 and self.case=="host" and n.startswith("s1_bj_1_2_j")
                    f.write(f"{n},{i},{i+41},{stamp},1,{50*bad},{1048576*bad},R\n")

    def read_leg(self,c,root,n,k,variant,mode,refs):
        self.assertEqual(variant,"os"+k)
        ms = 4000 if k=="a" else 3800
        if k in "jt":
            ms = 3785 if self.case=="noise" else 3750
            if self.case=="direction" and n.startswith("s2_"):
                ms = 3900
        if n.startswith(("ns_","bs_","rs_")) and n.endswith("_2_"+k):
            ms *= 1.003 if k=="a" else 1.006
        row = dict(leg=n,arm=k,mode=mode,ms=ms,sps=2048000/ms,start="",end="")
        phase,steps = [],[]
        for dev in (6,7):
            if mode=="phase":
                vals = {f:1 for f in reducer.PHASES}
                vals["batch"] = 165
                if n.startswith(("nf_","bf_","rf_")) and n.endswith("_2_"+k):
                    vals["batch"] += 3 if k=="a" else 1
                if self.case=="reverse" and dev==7 and k in "jt":
                    vals["batch"] += 10 if n.startswith("f1_") else -5
                phase.append(dict(run=n,arm=k,device=dev,**vals))
            if mode=="profile":
                for step in [4,5,6]:
                    free = 80 if self.case=="free" and dev==7 and k=="j" else step
                    steps.append(dict(run=n,arm=k,device=dev,step=step,free_ms=free,
                                      stage_ms=100+step,computing_ms=75,nonoverlap_ms=25))
        return row,phase,steps

    def run_formal(self,arms):
        for stage in ("aa","steady","all","all"):
            dispatch.dispatch(arms,arms,"audit_os.json",stage,2)
        return read_csv(f"paired_{arms}_summary.csv")[0]

    def test_direct_and_increments(self):
        for arms,count in (("bj",24),("rt",24),("aj",20),("at",20)):
            with self.subTest(arms=arms):
                self.calls.clear()
                row = self.run_formal(arms)
                self.assertEqual(row["pair"],"->".join(arms))
                self.assertEqual(len(set(self.calls)),count)
                self.assertEqual(len(self.calls),count)
                self.assertEqual([variant for n,variant,m in self.calls if n.startswith(("s1_","s2_","s3_","s4_"))],
                                 ["os"+k for k in (arms+arms[::-1])*2])
                self.assertEqual(row["all_off_reference"],str(arms[0]=="a"))
                self.assertAlmostEqual(float(row["threshold_pct"]),.3 if arms[0]=="a" else .6)
                for arm in "br":
                    self.assertEqual(bool(row[arm*2+"_pct"]),arm==arms[0])
                levels = read_csv(f"paired_{arms}_levels.csv")
                self.assertEqual(len(levels),4)
                for r in levels:
                    self.assertAlmostEqual(float(r["free_pct"]),100*30/630)
                self.assertEqual(len(read_csv(f"paired_{arms}_health.csv")),2*(count-4))
                with self.assertRaises(ValueError):
                    diag.dispatch(Path("."),arms)

    def test_noise_stops_before_phase(self):
        self.case = "noise"
        self.assertEqual(self.run_formal("rt")["verdict"],"timing_unconfirmed")
        self.assertEqual(len(self.calls),16)
        with self.assertRaises(ValueError):
            diag.dispatch(Path("."),"rt")

    def test_opposite_direction_fails_even_with_three_positive_pairs(self):
        self.case = "direction"
        row = self.run_formal("bj")
        self.assertEqual(row["verdict"],"timing_unconfirmed")
        self.assertEqual(row["positive"],"3")
        self.assertLess(float(row["reverse"]),0)
        self.assertEqual(len(self.calls),16)

    def test_either_rank_can_fail_free_limit(self):
        self.case = "free"
        row = self.run_formal("aj")
        self.assertEqual(row["verdict"],"free_limit_failed")
        self.assertEqual(row["free_limit"],"False")
        self.assertEqual(len(read_csv("paired_aj_eight.csv")),2)

    def test_single_direction_contamination(self):
        self.case = "reverse"
        for arms,count in (("bj",20),("rt",20),("aj",16),("at",16)):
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
        self.run_formal("bj")
        self.assertEqual(len(self.calls),26)
        bad, = read_csv("paired_bj_excluded.csv")
        self.assertEqual(bad["block"],"steady1")
        self.assertIn("host interference",bad["reason"])
        self.assertEqual(len(bad["legs"].split()),2)
        state = reducer.load(Path("paired_bj.json"))
        self.assertEqual(state["blocks"]["steady1"]["trial"],2)
        for file in Path(".").glob("*/rank*/metrics.json"):
            os.utime(file,(1000,1000))
        result,_ = reducer.summarize(Path("."),state)
        self.assertEqual(len(result["health"]),40)
        self.assertTrue(all(x["end_mtime"]==1800000000 for x in result["health"]))


class Audit(unittest.TestCase):
    @staticmethod
    def fixture(arms):
        # In-memory test values. These are never experimental observations.
        a,b = arms
        names = ["v"+a+"1", "v"+a+"2", "v"+b]
        data = dict(pairs=[arms],elf=reducer.ELF,legs={},numeric={},hits={})
        settings = {"a":(0,0,0), "b":(1,1,0), "j":(1,1,1), "r":(0,1,0), "t":(0,1,1)}
        for name in names:
            k = name[1]
            d,r,j = settings[k]
            data["legs"][name] = dict(run=name,arm="os"+k,mode="audit",bits="00000",ranks=2,
                                    batch_per_rank=1024,warmup=2,measured=3,skipped=[0,0],
                                    dense_samples_equal=True,sampling_complete=True,external_pids_sampled=[])
            data["hits"][name] = [dict(run=name,device=6+i,stage_hits=5*r*i,out_hits=5*j*(1-i),
                    ready=140*d,replay=140*d,joined=140*d,bound_mark=140*d,bound_ready=138*d,
                    bound_wait=d,input_record=700*d,unpack_record=8400*d,progress_record=0,progress_wait=0,
                    integer_visits=0,integer_frames=0,integer_calls=0,integer_input=0,integer_join=0,
                    integer_wait=0,integer_reuse=0,integer_fallback=0,integer_rebind_fallback=0,
                    integer_unexpected=0,integer_demand_activated=0,integer_demand_inactive=0,
                    integer_demand_fallback=0) for i in (0,1)]
        sizes = dict(logits=5,grad=14,updated=7,dense=3,lookup=3)
        for first,last in ((0,1),(0,2),(1,2)):
            data["numeric"][names[first]+"-"+names[last]] = {
                rank:dict(reference=names[first],loss_max_abs=0,maxima=dict.fromkeys(sizes,0),
                          detail={f"{k}_{i}":{"rel_l2":0} for k,n in sizes.items() for i in range(n)})
                for rank in ("0","1")}
        return data

    def test_audit_requires_direct_pair_and_rejects_changed_hits(self):
        for arms in ("bj","rt","aj","at"):
            data = self.fixture(arms)
            with self.subTest(arms=arms), patch.object(reducer, "load", return_value=data):
                reducer.validate_audit(Path("."),"audit_os.json",arms)
                name = "v"+arms[1]
                data["hits"][name][0]["out_hits"] = 0
                with self.assertRaises(ValueError):
                    reducer.validate_audit(Path("."),"audit_os.json",arms)
                data["hits"][name][0]["out_hits"] = 5
                data["hits"][name][1]["out_hits"] = 5
                with self.assertRaises(ValueError):
                    reducer.validate_audit(Path("."),"audit_os.json",arms)

    def test_wrong_baseline_stale_elf_and_bad_samples(self):
        data = self.fixture("bj")
        with patch.object(reducer, "load", return_value=data):
            with self.assertRaises(ValueError):
                reducer.validate_audit(Path("."),"audit_os.json","aj")
            data["elf"] = reducer.STOCK
            with self.assertRaises(ValueError):
                reducer.validate_audit(Path("."),"audit_os.json","bj")
            data["elf"] = reducer.ELF
            data["numeric"]["vb2-vj"]["1"]["detail"]["grad_0"]["rel_l2"] = .0301
            with self.assertRaises(ValueError):
                reducer.validate_audit(Path("."),"audit_os.json","bj")

    def test_control_drift_for_each_control(self):
        for arm in "abr":
            base = {("steady",arm):[{"ms":3800},{"ms":3800}]}
            pair = [{"arm":arm,"ms":3800},{"arm":"j","ms":3500}]
            self.assertIsNone(reducer.assess("steady1","steady",pair,base))
            pair[0]["ms"] = 3900
            self.assertIn("drift",reducer.assess("steady1","steady",pair,base))


if __name__=="__main__":
    unittest.main()
