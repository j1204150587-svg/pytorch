"""CPU-only tests for the optional event-ordered storage reuse variant."""
import os
import unittest
from unittest import mock

import torch

import patch_pool
import test_host


def load(pool=True, active=True, audit=True):
    # The test device lives on CPU. Let its tensors pass the NPU consume
    # helper, otherwise the v1 CPU early return skips all storage markers.
    def candidate(source):
        data = patch_pool.patch(source)
        marker = b'        if tensor.device.type == "cpu":\n            return'
        assert data.count(marker) == 1
        return data.replace(marker, b"        if False:\n            return")

    key = "TORCH_NPU_CKPT_SIDE_POOL"
    with mock.patch.dict(os.environ, {}), mock.patch.object(test_host, "patch", candidate):
        if pool:
            os.environ[key] = "1"
        else:
            os.environ.pop(key, None)
        return test_host.load_candidate(active=active, diagnostics=audit)


def one(t):
    return t.sin().cos()


def chain(m, x, length=3):
    y = x
    for _ in range(length):
        y = m.checkpoint(one, y, use_reentrant=False)
    return y.sum()


def fake_erase(d):
    def erase(tensor, stream):
        d.trace.append(("erase", d.active.label, stream.label))
    return erase


class StorageReuse(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(1., 5., requires_grad=True)

    def test_reuse_order_and_tail(self):
        m = load()
        with test_host.simulate(m) as d:
            m._npu_ckpt_erase_api = lambda: fake_erase(d)
            chain(m, self.x).backward()
            expected = [("record", "main")] * 3
            for j in range(3):
                expected += [("wait", "side", "main"), ("storage", "side"), ("record", "side")]
                if j:
                    expected += [("record", "main")]
                expected += [("wait", "main", "side")]
                if j:
                    expected += [("wait", "side", "main"), ("erase", "side", "main")]
                expected += [("storage", "main")] * 2
            self.assertEqual(d.trace, expected)
            c = m._npu_ckpt_counts
            self.assertEqual([c[k] for k in ("pool_open", "pool_stash", "pool_input",
                                              "pool_wait", "pool_erase_call", "pool_tail")],
                             [1, 3, 3, 2, 2, 1])
            self.assertEqual(c["pool_logical_bytes"], 32)
            self.assertIsNone(m._npu_ckpt_tls.pool_ref())
            self.assertIs(d.active, d.base)
            grad, = torch.autograd.grad(one(one(one(self.x))).sum(), self.x)
            torch.testing.assert_close(self.x.grad, grad)

    def test_alias_and_python_owner_are_protected(self):
        for share in ("python", "storage", "tensorimpl", "none"):
            m = load()
            with test_host.simulate(m) as d:
                m._npu_ckpt_erase_api = lambda: fake_erase(d)
                original = m._npu_ckpt_stash
                other = []

                def save(ticket, t):
                    original(ticket, t)
                    if torch._C._storage_address(t) in ticket.input_storages:
                        return
                    if share == "python":
                        other.append(t)
                    elif share == "storage":
                        other.append(t.detach())
                    elif share == "tensorimpl":
                        # A saved-tensor container can hold a TensorImpl even
                        # when the Python refcount of t is otherwise minimal.
                        other.append(torch.utils.dlpack.to_dlpack(t))

                m._npu_ckpt_stash = save
                chain(m, self.x).backward()
                c = m._npu_ckpt_counts
                self.assertEqual(c["pool_erase_call"], 2 if share == "none" else 0, share)
                self.assertEqual(c["pool_shared"], 0 if share == "none" else 2, share)
                self.assertEqual(c["unpack_record"], 6)

    def test_deduplicate_shared_storage_after_both_uses(self):
        m = load()
        with test_host.simulate(m) as d:
            m._npu_ckpt_erase_api = lambda: fake_erase(d)

            def fn(t):
                a = t.sin()
                return a * a

            y = self.x
            for _ in range(2):
                y = m.checkpoint(fn, y, use_reentrant=False)
            y.sum().backward()
            c = m._npu_ckpt_counts
            self.assertEqual(c["pool_duplicate"], 2)
            self.assertEqual(c["pool_stash"], 2)
            self.assertEqual(c["pool_erase_call"], 1)
            self.assertEqual(c["unpack_record"], 6)

    def test_no_pool_or_missing_api(self):
        for enabled in (False, True):
            m = load(pool=enabled)
            with test_host.simulate(m) as d:
                m._npu_ckpt_erase_api = lambda: None
                chain(m, self.x).backward()
                self.assertEqual(m._npu_ckpt_counts["pool_unavailable"], 3 if enabled else 0)
                self.assertEqual(m._npu_ckpt_counts["pool_open"], 0)
                self.assertEqual(d.trace.count(("record", "main")), 3)
                self.assertEqual(d.trace.count(("storage", "main")), 6)

    def test_separate_graph_tasks_and_no_audit(self):
        m = load(audit=False)
        with test_host.simulate(m) as d:
            m._npu_ckpt_erase_api = lambda: fake_erase(d)
            z = chain(m, self.x)
            z.backward(retain_graph=True)
            z.backward()
            self.assertIsNone(m._npu_ckpt_tls.pool_ref())
            chain(m, self.x).backward()
            self.assertEqual(d.trace.count(("erase", "side", "main")), 4)
            self.assertEqual(dict(m._npu_ckpt_counts), {})

    def test_replay_failure_does_not_erase(self):
        m = load()
        with test_host.simulate(m) as d:
            m._npu_ckpt_erase_api = lambda: fake_erase(d)

            def fn(t):
                if d.active is not d.base:
                    raise RuntimeError("replay failed")
                return one(t)

            y = m.checkpoint(fn, self.x, use_reentrant=False)
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                chain(m, y, 1).backward()
            self.assertIs(d.active, d.base)
            self.assertEqual(m._npu_ckpt_counts["joined"], 2)
            self.assertEqual(m._npu_ckpt_counts["pool_erase_call"], 0)
            self.assertEqual(d.trace[-1], ("wait", "main", "side"))


if __name__ == "__main__":
    unittest.main()
