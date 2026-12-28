"""CPU autograd and event simulation for the separate pacing prototype."""
import os
import unittest
from unittest import mock

import torch

import patch_bounded
import test_host


def load(bound=None, active=True):
    key = "TORCH_NPU_CKPT_SIDE_BOUND"
    with mock.patch.dict(os.environ, {}), mock.patch.object(test_host, "patch", patch_bounded.patch):
        if bound is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(bound)
        return test_host.load_candidate(active=active)


class Marker:
    def __init__(self, device, index, complete):
        self.trace = device.trace
        self.index = index
        self.complete = complete
        self.trace.append(("mark", index))

    def query(self):
        self.trace.append(("query", self.index))
        return self.complete

    def synchronize(self):
        self.trace.append(("sync", self.index))
        self.complete = True


class Pacing(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(1., 5., requires_grad=True)

    def chain(self, module, length):
        y = self.x
        for _ in range(length):
            y = module.checkpoint(torch.sin, y, use_reentrant=False)
        return y.sum()

    def test_lagged_marker_and_complete_fast_path(self):
        m = load(2)
        with test_host.simulate(m) as d:
            y = self.chain(m, 4)
            self.assertEqual(d.trace, [("record", "main")] * 4)
            d.trace.clear()
            indices = iter(range(1, 5))

            def record():
                index = next(indices)
                return Marker(d, index, index == 2)

            with mock.patch.object(d.base, "record_event", record):
                y.backward()
            expected = []
            handoff = [("wait", "side", "main"), ("storage", "side"),
                       ("record", "side"), ("wait", "main", "side")]
            for k in range(1, 5):
                if k > 1:
                    expected.append(("query", k - 1))
                    if k != 3:
                        expected.append(("sync", k - 1))
                expected.append(("mark", k))
                expected.extend(handoff)
            self.assertEqual(d.trace, expected)
            counts = m._npu_ckpt_counts
            self.assertEqual([counts[k] for k in ("ready", "replay", "joined", "bound_mark",
                                                  "bound_wait", "bound_ready")], [4, 4, 4, 4, 2, 1])
            self.assertIs(d.active, d.base)
            expected_grad, = torch.autograd.grad(self.x.sin().sin().sin().sin().sum(), self.x)
            torch.testing.assert_close(self.x.grad, expected_grad)

    def test_bound_off_by_default(self):
        for bound in [None, 0, 1]:
            m = load(bound)
            with test_host.simulate(m) as d:
                self.x.grad = None
                self.chain(m, 3).backward()
                self.assertEqual(d.trace.count(("record", "main")), 3)
                self.assertEqual(m._npu_ckpt_counts["replay"], 3)
                self.assertFalse(hasattr(m._npu_ckpt_tls, "marks"))
                torch.testing.assert_close(self.x.grad,
                                           self.x.cos() * self.x.sin().cos() * self.x.sin().sin().cos())

    def test_no_mark_when_replay_disabled(self):
        m = load(2, active=False)
        self.chain(m, 2).backward()
        self.assertFalse(hasattr(m._npu_ckpt_tls, "marks"))
        torch.testing.assert_close(self.x.grad, self.x.cos() * self.x.sin().cos())

    def test_same_stream_two_graph_tasks(self):
        m = load(2)
        with test_host.simulate(m) as d:
            for k in [1, 2]:
                y = self.chain(m, 1)
                with mock.patch.object(d.base, "record_event", lambda: Marker(d, k, False)):
                    y.backward()
            self.assertEqual([x for x in d.trace if x[0] in ("query", "sync", "mark")],
                             [("mark", 1), ("query", 1), ("sync", 1), ("mark", 2)])
            torch.testing.assert_close(self.x.grad, 2 * self.x.cos())

    def test_raised_replay_keeps_join(self):
        m = load(2)
        with test_host.simulate(m) as d:
            def fn(t):
                if d.active is not d.base:
                    raise RuntimeError("failed on side")
                return t.sin().sum()

            y = m.checkpoint(fn, self.x, use_reentrant=False)
            with mock.patch.object(d.base, "record_event", lambda: Marker(d, 1, False)):
                with self.assertRaisesRegex(RuntimeError, "failed on side"):
                    y.backward()
            self.assertIs(d.active, d.base)
            self.assertFalse(m._npu_ckpt_tls.active)
            self.assertEqual(d.trace[-2:], [("record", "side"), ("wait", "main", "side")])
            self.assertEqual(m._npu_ckpt_counts["bound_mark"], 1)
            self.assertEqual(m._npu_ckpt_counts["joined"], 1)


if __name__ == "__main__":
    unittest.main()
