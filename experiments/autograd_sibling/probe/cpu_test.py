"""CPU-only invariants for the sibling observer. Run with Python 3.12 and torch 2.10."""
import gc
import json
import weakref
import unittest

import torch
import torch.utils.checkpoint as cp
from sibling_trace import Snapshot
from verify import Graph, analyse_step, table


def fn(x, a, b, c, s, t):
    def one(w, scale):
        v = (x @ w.t()).view(2, 3, 2, 4)
        if scale is not None:
            z = v.float()
            v = scale * (z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6))
        return v.transpose(1, 2)
    q, k, v = one(a, s), one(b, t), one(c, None)
    return (q * k + v).square()


def run(step, observed):
    torch.manual_seed(1300 + step)
    args = [torch.randn(*shape, requires_grad=True)
            for shape in [(6, 8)] + [(8, 8)] * 3 + [(4,)] * 2]
    out = cp.checkpoint(fn, *args, use_reentrant=False).sum()
    refs = [weakref.ref(x) for x in [out] + args]
    snap = Snapshot(torch, step) if observed else None
    if snap:
        snap.attach(out.grad_fn)
    out.backward()
    sample = snap.finish() if snap else None
    result = [out.item()] + [x.grad.tolist() for x in args]
    return result, refs, snap, sample


class TestSnapshot(unittest.TestCase):
    def test_structural_replay(self):
        sample = json.loads(json.dumps(run(0, True)[3]))
        r = analyse_step(sample, cpu=True)
        self.assertEqual((r["steps"][0]["hits"], r["steps"][0]["false_positives"]), (2, 0))
        self.assertEqual([w["matrix_late"] for w in r["windows"]], [2, 1])
        self.assertEqual([w["candidates"] for w in r["windows"]], [2, 1])
        for w in r["windows"]:
            for field in ("early_single", "same_task_thread", "entry_view", "view_alias",
                          "fork_from_view", "linked", "independent_fork_outputs"):
                self.assertEqual(w[field], 1)
            self.assertEqual(w["branch_matrix_overlap"], 0)
        for rows in r.values():
            self.assertEqual(table(rows), table(json.loads(json.dumps(rows))))
        original = Graph(sample).viable()
        names = sample["names"]
        sample["names"] = ["opaque"] * len(names)
        self.assertEqual(Graph(sample).viable(), original)
        sample["names"] = names
        target = r["windows"][0]
        # A changed version must remain visible even when the storage token agrees.
        sample["nodes"][target["u"]][3][3][0][4] += 1
        self.assertEqual(analyse_step(sample, cpu=True)["windows"][0]["entry_view"], 0)
        sample["order"][0] = 1
        with self.assertRaises(ValueError):
            analyse_step(sample, cpu=True)

    def test_checkpoint(self):
        for step in range(5):
            expected = run(step, False)[0]
            actual, refs, snap, r = run(step, True)
            self.assertEqual(expected, actual)
            self.assertFalse(r["errors"])
            nodes = r["nodes"]
            self.assertEqual(r["removed"], 2 * len(nodes))
            self.assertEqual(sorted(r["order"]), list(range(-len(nodes), len(nodes))))
            self.assertEqual(r["step"], step)
            self.assertTrue(all(n[3][0] < n[4][0] for n in nodes))
            self.assertTrue(all(n[4][4] for n in nodes))
            # A leaf receives three separate contributions, one from each branch.
            by_dst = {}
            for n in nodes:
                for dest, _ in n[2]:
                    if dest >= 0:
                        by_dst.setdefault(dest, []).append(n[4][0])
            leaves = [i for i, n in enumerate(nodes) if r["names"][n[0]] == "AccumulateGrad"]
            parents, = [by_dst[i] for i in leaves if len(by_dst[i]) == 3]
            self.assertLess(min(parents), max(parents))
            self.assertFalse(snap.storage or snap.impls or snap.handles)
            self.assertIsInstance(json.dumps(r, allow_nan=False), str)
            gc.collect()
            self.assertTrue(all(ref() is None for ref in refs))

    def test_no_unpack(self):
        class SavedButUnused(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * 2

            @staticmethod
            def backward(ctx, grad):
                return grad * 2

        calls = []
        x = torch.randn(4, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(
                lambda t: calls.append("pack") or t.detach(),
                lambda t: calls.append("unpack") or t):
            out = SavedButUnused.apply(x).sum()
        snap = Snapshot(torch, 0)
        snap.attach(out.grad_fn)
        out.backward(retain_graph=True)
        r = snap.finish()
        self.assertEqual(calls, ["pack"])
        self.assertFalse(r["errors"])
        before = json.dumps(r)
        out.backward()
        self.assertEqual(before, json.dumps(r))
        self.assertEqual(calls, ["pack"])
        self.assertEqual(x.grad.tolist(), [4.] * 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
