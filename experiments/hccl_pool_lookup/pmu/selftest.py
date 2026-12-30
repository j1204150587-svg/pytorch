"""Offline synthetic controls only. Does not load a native library, Torch or NPU."""
from contextlib import redirect_stdout
import copy
import ctypes
import functools
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import replay


def fake_call(tmp):
    entry = tmp / "workload" / "train.py"
    entry.parent.mkdir()
    lines = [""] * 294
    lines[1] = "def run():"
    lines[205] = "    value = 0"
    lines[220] = "    for step in range(5):"
    lines[221] = "        if step == 2:"
    lines[222] = "            value += 1"
    lines[267] = "        assert gather() == 42"
    lines[292] = "    value += 1"
    lines[293] = "run()"
    entry.write_text("\n".join(lines[1:]), encoding="utf-8")
    api = tmp / "distributed_c10d.py"
    api.write_text("def all_gather_into_tensor(): return 42", encoding="utf-8")
    fn = runpy.run_path(str(api))["all_gather_into_tensor"]

    @functools.wraps(fn)
    def wrapper():
        return fn()

    env = dict(JD_MODE="inspect", RANK="1", WORLD_SIZE="2", LOCAL_RANK="1", ASCEND_RT_VISIBLE_DEVICES="6,7",
               TORCH_NPU_HCCL_STAGE_LOOKUP="1", TORCH_NPU_HCCL_STAGE_INPUT="1", TORCH_NPU_HCCL_STAGE_OUTPUT="0",
               TORCH_NPU_CKPT_SIDE_STREAM="1", TORCH_NPU_CKPT_SIDE_AUDIT="0", TORCH_NPU_HCCL_STAGE_AUDIT="0")
    argv = [str(entry), "--warmup-steps", "2", "--measure-steps", "3", "--output-dir", str(tmp)]
    sim = Mock()
    sim.open_group.return_value = 0

    def snapshot(buf):
        i = sim.snapshot.call_count
        buf[:] = [i * 1000, i * 1000, i * 700, 15, 0, 0, 6, i * 700, i * 700,
                  i * 2000, i * 3000, i * 100, i * 200, i * 40, i * 60, i * 1000 + 50]
        return 0

    sim.snapshot.side_effect = snapshot
    (tmp / "rank001").mkdir()
    modules = {"torch.distributed.distributed_c10d": SimpleNamespace(all_gather_into_tensor=wrapper)}
    with patch.object(ctypes, "PyDLL", return_value=sim), patch.dict(sys.modules, modules), \
            patch.dict(os.environ, env), patch.object(sys, "argv", argv):
        m = runpy.run_path(str(Path(__file__).with_name("measure.py")))
        m["install"].__globals__["TRAIN_SHA"] = hashlib.sha256(entry.read_bytes()).hexdigest()
        m["install"]()
        exec(compile(entry.read_bytes(), str(entry), "exec"), {"gather": wrapper})
        sys.monitoring.free_tool_id(m["TOOL"])
    data = replay.load(tmp / "rank001" / "pmu.json")
    assert [item["stop"][0] for item in data["steps"]] == [2000, 4000, 6000, 8000, 10000]
    assert sim.open_group.call_count == sim.close_group.call_count == 1
    assert data["source_sha256"] == hashlib.sha256(api.read_bytes()).hexdigest()
    return data


def main(tmp):
    with redirect_stdout(StringIO()):
        sample = fake_call(tmp)
    # Substitute hashes only for this test process. No recorded data is reused.
    replay.SOURCE, replay.TRAIN = sample["source_sha256"], sample["train_sha256"]
    for seq, run in enumerate(replay.ORDER):
        (tmp / (run + ".exit")).write_text("0")
        (tmp / (run + ".devices")).write_text(
            "4 1 pt_elastic\n5 4 python3\n6 4 python3\nProcess id: 5\nProcess id: 6\n")
        (tmp / (run + ".log")).write_text("variant test 00000 mode inspect\n")
        for rank in (0, 1):
            directory = tmp / run / f"rank{rank:03d}"
            directory.mkdir(parents=True)
            v = copy.deepcopy(sample)
            v.update(rank=rank, device=6 + rank, lookup=int(run[1] == "l"))
            for item in v["steps"]:
                for name in ("start", "stop"):
                    item[name][1] += seq * 50000
                if v["lookup"] and rank == 1 and item["step"] > 2:
                    for index in (2, 9, 10, 13, 14):
                        item["stop"][index] = item["start"][index] + (item["stop"][index] - item["start"][index]) // 4
            r = dict(rank=rank, device=f"npu:{rank}", world_size=2, warmup_steps=2, profiled=False,
                     audited_losses=False, audit_updates=False, encoder_layers=28, num_experts=32,
                     top_k=5, encoder_trainable_parameters=2995716096, seed=1234, batch_size_per_rank=1024,
                     checkpoint_layers=True, libtorch_npu={"test": "a" * 64}, switches={})
            m = dict(steps=3, step_shapes=[1, 2, 3], global_steps=5, skipped_steps=0, profiled=False, last_loss=.3)
            ds = dict(train_micro_batch_size_per_gpu=1024, gradient_accumulation_steps=1,
                      zero_optimization=dict(stage=1, overlap_comm=False), bf16=dict(enabled=True))
            for key, val in (("pmu", v), ("runtime", r), ("metrics", m), ("deepspeed", ds)):
                (directory / (key + ".json")).write_text(json.dumps(val))
    rows = replay.collect(tmp)
    legs, pairs = replay.summarize(rows)
    assert (len(rows), len(legs), len(pairs)) == (40, 8, 4)
    assert [p["cpu_us_saved_pct"] for p in pairs] == [0, 75, 0, 75]
    assert [p["pmu_gate_only"] for p in pairs] == [None, 1, None, 1]
    with redirect_stdout(StringIO()):
        replay.main(tmp, tmp / "output")
    bad = tmp / "pl2/rank001/pmu.json"
    good = replay.load(bad)
    for reason in ("missing sample", "bad coverage", "wrong switch"):
        data = copy.deepcopy(good)
        if reason == "missing sample":
            data["steps"].pop()
        elif reason == "bad coverage":
            data["steps"][3]["stop"][8] -= 100
        else:
            data["lookup"] = 0
        bad.write_text(json.dumps(data))
        try:
            replay.collect(tmp)
        except ValueError as exc:
            assert "pl2/rank1" in str(exc)
        else:
            raise AssertionError(reason)
    print("PASS synthetic API callbacks, 40-call replay, BLLB pairing and 3 invalid data checks")


if __name__ == "__main__":
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        main(Path(tmp))
