import os
import types
import unittest
from unittest import mock
import torch
import patch_progress
import test_host


def load(value="50,80", bound="2", active=True):
    with mock.patch.dict(os.environ, {"TORCH_NPU_CKPT_SIDE_BOUND": bound,
                                     "TORCH_NPU_CKPT_PROGRESS": value}), \
            mock.patch.object(test_host, "patch", patch_progress.patch):
        return test_host.load_candidate(active=active)


class Progress(unittest.TestCase):
    def test_disabled(self):
        for m in (load("0"), load(bound="0"), load(active=False)):
            self.assertIsNone(m._npu_ckpt_progress)

    def test_bounds(self):
        for value in ["1", "5,0", "100,3", "1,50,2", "a,5"]:
            with self.assertRaises(ValueError):
                load(value)

    def test_pacing(self):
        m, d = load(), test_host.Device()
        side = d.Stream("cpu")
        with mock.patch.object(torch._C, "_current_graph_task_id", lambda: 8):
            t = types.SimpleNamespace(origin=d.base, module=d, gid=8)
            prev = m._NpuReplayPacing(t, side, 5)
            prev.consumed(t, d.base)
            prev.consumed(t, d.base)
            self.assertFalse(d.trace)
            prev.consumed(t, d.base)
            self.assertEqual(d.trace,[("record","main")])
            b = m._NpuReplayPacing(t, side, 7)
            with d.stream(side):
                for i in range(1,6):
                    b.on_pack(t, i)
                self.assertEqual(len(d.trace), 1)
                b.on_pack(t, 6)
                b.on_pack(t, 7)
                self.assertEqual(d.trace,[("record","main"),("wait","side","main")])
            b.consumed(t, d.base)
            b.consumed(t, d.base)
            b.consumed(t, d.base)
            b.consumed(t, d.base)
            t.gid += 1
            self.assertIsNone(m._NpuReplayPacing(t, side, 9).previous)

    def test_secondary_stream_and_skipped(self):
        m, d = load(), test_host.Device()
        s = d.Stream("cpu")
        t = types.SimpleNamespace(origin=d.base, module=d, gid=1)
        with mock.patch.object(torch._C, "_current_graph_task_id", lambda: 1):
            a = m._NpuReplayPacing(t, s, 1)
            a.consumed(t, s)
            self.assertFalse(d.trace)
            b = m._NpuReplayPacing(t, s, 1)
            b.consumed(t, d.base)
            a = m._NpuReplayPacing(t, s, 1)
            self.assertIsNotNone(a.previous)
            a.on_pack(t, 1)
            self.assertEqual(len(d.trace), 1)
            self.assertIsNone(m._NpuReplayPacing(t, s, 1).previous)


if __name__ == "__main__":
    unittest.main()
