"""CPU-only unit tests. Simulated streams cannot verify hardware ordering."""
import contextlib
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import torch
from patch_checkpoint import patch


def load_candidate(active=True, diagnostics=True):
    path = Path(__file__).resolve().parent.parent / "refs" / "checkpoint.py"
    source = patch(path.read_bytes())
    module = types.ModuleType("checkpoint_side_test")
    module.__file__ = str(path)
    with mock.patch.dict(os.environ, {
        "TORCH_NPU_CKPT_SIDE_STREAM": str(int(active)),
        "TORCH_NPU_CKPT_SIDE_AUDIT": str(int(diagnostics)),
    }):
        exec(compile(source, str(path), "exec"), module.__dict__)
    return module


class Stream:
    device = torch.device("cpu")

    def __init__(self, owner, label):
        self.owner = owner
        self.label = label

    def record_event(self):
        self.owner.trace.append(("record", self.label))
        return self.label

    def wait_event(self, event):
        self.owner.trace.append(("wait", self.label, event))

    def synchronize(self):
        self.owner.trace.append(("host_sync", self.label))


class Device:
    def __init__(self):
        self.trace = []
        self.active = self.base = Stream(self, "main")
        self.capture = False

    def current_stream(self, *args):
        return self.active

    def default_stream(self):
        return self.base

    def is_initialized(self):
        return True

    def is_current_stream_capturing(self):
        return self.capture

    def Stream(self, device):
        return Stream(self, "side")

    @contextlib.contextmanager
    def stream(self, side):
        before = self.active
        self.active = side
        try:
            yield
        finally:
            self.active = before


@contextlib.contextmanager
def simulate(module):
    # Force forward through the event helper using CPU inputs. All real autograd
    # operations and checkpoint state transitions still run on the CPU.
    d = Device()
    hook = module._checkpoint_hook

    @contextlib.contextmanager
    def with_ticket(frame):
        fn = frame.recompute_fn
        pairs = dict(zip(fn.__code__.co_freevars, fn.__closure__))
        ctx = frame.input_saver.grad_fn
        kwargs, *args = ctx.get_args(ctx.saved_tensors)
        with module._npu_ckpt_frame(frame, pairs["fn"].cell_contents,
                                   args, kwargs, module.noop_context_fn, True, d):
            with hook(frame):
                yield

    def record(tensor, stream):
        d.trace.append(("storage", stream.label))

    with mock.patch.object(module, "_checkpoint_hook", with_ticket), \
         mock.patch.object(torch.Tensor, "record_stream", record):
        yield d


class Scheduling(unittest.TestCase):
    def setUp(self):
        self.m = load_candidate()
        self.x = torch.arange(1., 5., requires_grad=True)

    def checkpoint(self, fn, **kwargs):
        return self.m.checkpoint(fn, self.x, use_reentrant=False, **kwargs)

    def test_real_cpu_fallback(self):
        for m in [self.m, load_candidate(False, True), load_candidate(False, False)]:
            self.x.grad = None
            z = m.checkpoint(lambda t: (t * t).sum(), self.x, use_reentrant=False)
            z.backward()
            torch.testing.assert_close(self.x.grad, self.x * 2)
            self.assertEqual(m._npu_ckpt_counts["replay"], 0)

    def test_first_unpack_then_retain(self):
        calls = []
        with simulate(self.m) as d:
            def fn(t):
                calls.append(d.active.label)
                return (t.cos() * t).sum()
            z = self.checkpoint(fn)
            self.assertEqual(calls, ["main"])
            self.assertEqual(d.trace, [("record", "main")])
            z.backward(retain_graph=True)
            self.assertEqual(calls, ["main", "side"])
            self.assertEqual(d.trace, [("record", "main"), ("wait", "side", "main"),
                                       ("storage", "side"), ("record", "side"),
                                       ("wait", "main", "side")])
            self.assertIs(d.active, d.base)
            z.backward()
            self.assertEqual(calls, ["main", "side", "main"])
            torch.testing.assert_close(self.x.grad, 2 * (self.x.cos() - self.x.sin() * self.x))
            self.assertEqual(self.m._npu_ckpt_counts["fallback_graph"], 1)

    def test_no_demand(self):
        with simulate(self.m) as d:
            self.checkpoint(lambda t: t.sin())
            self.assertEqual(d.trace, [("record", "main")])
            self.assertEqual(self.m._npu_ckpt_counts["replay"], 0)

    def test_forward_capture(self):
        with simulate(self.m) as d:
            d.capture = True
            self.checkpoint(lambda t: t.sin().sum()).backward()
            self.assertEqual(d.trace, [])
            self.assertEqual(self.m._npu_ckpt_counts["fallback_no_ticket"], 1)

    def test_backward_capture(self):
        with simulate(self.m) as d:
            z = self.checkpoint(lambda t: t.sin().sum())
            d.capture = True
            z.backward()
            self.assertEqual(d.trace, [("record", "main")])
            self.assertEqual(self.m._npu_ckpt_counts["fallback_stream"], 1)

    def test_first_order_only(self):
        with simulate(self.m) as d:
            z = self.checkpoint(lambda t: t.sin().sum())
            g, = torch.autograd.grad(z, self.x, create_graph=True)
            g.sum().backward()
            self.assertEqual(self.m._npu_ckpt_counts["fallback_graph"], 1)
            torch.testing.assert_close(self.x.grad, -self.x.sin())

    def test_replay_exception(self):
        calls = []
        with simulate(self.m) as d:
            def fn(t):
                calls.append(d.active.label)
                if d.active is not d.base:
                    raise RuntimeError("replay raised")
                return (t * t).sum()
            z = self.checkpoint(fn)
            with self.assertRaisesRegex(RuntimeError, "replay raised"):
                z.backward()
            self.assertEqual(calls, ["main", "side"])
            self.assertEqual(d.trace[-2:], [("record", "side"), ("wait", "main", "side")])
            self.assertIs(d.active, d.base)

    def test_record_on_secondary_consumer(self):
        d = Device()
        t = self.m._NpuCheckpointTicket(d, d.base, None, None)
        t.done = "side"
        consumer = Stream(d, "reader")
        fake = types.SimpleNamespace(device=types.SimpleNamespace(type="npu"),
                                     layout=torch.strided, record_stream=mock.Mock())
        d.base.device = fake.device
        with d.stream(consumer):
            t.consume(fake)
        self.assertEqual(d.trace[-1], ("wait", "reader", "side"))
        fake.record_stream.assert_called_once_with(consumer)

    def test_rng_replay_does_not_advance(self):
        with simulate(self.m):
            torch.manual_seed(8)
            z = self.checkpoint(lambda t: (t * torch.rand_like(t)).sum())
            state = torch.get_rng_state()
            z.backward()
            self.assertTrue(torch.equal(torch.get_rng_state(), state))


if __name__ == "__main__":
    unittest.main()
