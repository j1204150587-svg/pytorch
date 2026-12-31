"""CPU only, PyTorch 2.10 eager. Run with -I -B. No edits to torch or a training program."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread

import torch
import torch.utils.checkpoint as cp
import torch.utils._python_dispatch as pd


OUT = Path(__file__).with_name("results.json")
UNSAFE = ("context_dispatch_error", "pop_inside_dispatch")
CASES = ("control", "context", "tls", "tls_bf16", "tls_one", "cold_write",
         "tls_dispatch_error", "tls_pre_error", "tls_post_error", "cold_unpack_error")


def check(ok, *detail):
    if not ok:
        raise AssertionError(detail)


def flags():
    return [pd.is_in_torch_dispatch_mode(), pd.is_in_torch_dispatch_mode(False),
            pd._is_in_any_mode_without_ignore_compile_internals]


def state():
    return dict(stack_depth=pd._len_torch_dispatch_stack(), flags=flags())


CLEAN = dict(stack_depth=0, flags=[False]*3)


def key(t):
    return (t.untyped_storage()._cdata, t.storage_offset(), tuple(t.shape),
            tuple(t.stride()), t.dtype, t._version)


class Probe(pd.TorchDispatchMode):
    def __init__(self, case, inputs):
        super().__init__()
        self.case = case
        self.public = case.startswith("context") or case == "pop_inside_dispatch"
        self.inputs = {key(t) for t in inputs}
        self.candidates = 0
        self.active = False
        self.trace = []
        self.peer = []
        self.saved_depth = 0
        self.saved = []
        self.ops = []
        self.writes = []
        self.entered = self.posted = False
        self.g_in = None
        self.g_out = None
        self.early = case in ("tls_one", "tls_dispatch_error", *UNSAFE)

    def peer_state(self):
        self.peer.append(state())

    def pre(self, grads):
        check(state() == CLEAN and not self.entered, "unclean pre")
        self.g_out, = grads
        self.source = key(self.g_out)
        self.entered = True
        if self.case != "control":
            if self.public:
                self.__enter__()
            else:
                pd._push_mode(self)
            check(pd._get_current_dispatch_mode() is self, "missing stack entry")
        self.inside = state()
        peer = Thread(target=self.peer_state)
        peer.start()
        peer.join()
        self.trace.append("pre")

    def post(self, grad_inputs, grad_outputs):
        check(not self.active, "operation guard still active")
        check(grad_outputs[0] is self.g_out, "caller gradient object changed")
        self.posted = True
        self.trace.append("post")
        self.g_in = grad_inputs
        if self.case != "control":
            check(pd._get_current_dispatch_mode() is self, "post mode mismatch")
            if self.public:
                self.__exit__(None, None, None)
            else:
                check(pd._pop_mode() is self, "wrong pop")
        check(state() == CLEAN, "unclean exit")

    def observe_unpacks(self, frame, event, value):
        # Independent diagnostic. A Python hook itself cannot be seen via ATen.
        if (event not in ("call", "return") or frame.f_code.co_filename != cp.__file__
                or frame.f_code.co_name not in ("pack_hook", "unpack_hook")):
            return
        hook = frame.f_code.co_qualname.split(".")[0] + "." + frame.f_code.co_name
        self.saved.append(dict(hook=hook, event=event,
                               own_mode=pd._get_current_dispatch_mode() is self))
        self.trace.append(hook+"."+event)
        if frame.f_code.co_name == "unpack_hook":
            self.saved_depth += 1 if event == "call" else -1

    def eligible(self, schema, args, kwargs):
        # An example restricted to the synthetic, audited and immutable CPU fixture.
        # Neither the schema name nor an op/shape/layer number selects the call.
        if (not self.early or self.candidates or self.saved_depth or kwargs
                or not args or not all(type(x) is torch.Tensor for x in args)
                or schema.is_mutable or any(r.alias_info for r in schema.returns)):
            return False
        sources = {key(t) for t in args}
        return self.source in sources and bool(sources & self.inputs) and sources <= self.inputs | {self.source}

    @contextmanager
    def operation(self):
        check(not self.active, "reentrant operation")
        self.active = True
        self.candidates += 1
        self.trace.append("operation.enter")
        try:
            yield
        finally:
            self.active = False
            self.trace.append("operation.exit")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        check(pd._get_current_dispatch_mode() is not self, "mode not temporarily removed")
        self.ops.append(str(func))
        self.trace.append(str(func))
        if func._schema.is_mutable:
            self.writes.append(str(func))
        move = self.eligible(func._schema, args, kwargs)
        with self.operation() if move else nullcontext():
            out = func(*args, **(kwargs or {}))
            if move:
                if self.case == "pop_inside_dispatch":
                    # Deliberate misuse. Only run this negative test in a subprocess.
                    self.__exit__(None, None, None)
                if self.case.endswith("dispatch_error"):
                    raise RuntimeError("injected operation error")
            return out


def inspect_trace(profile, cold):
    events = list(profile.function_events)
    def parent(e):
        return e.cpu_parent.name if e.cpu_parent else ""
    names = [(e.name, parent(e)) for e in events]
    node = "MulBackward0"
    outer = "autograd::engine::evaluate_function: "+node
    # Cold checkpoint replay enters a third aten::mul scope and exits it
    # via _StopRecomputationError before reaching __torch_dispatch__.
    check(names.count(("aten::mul",node)) == 2 + int(cold), "apply")
    check(names.count(("aten::sum",outer)) == names.count(("aten::view",outer)) == 1, "validation")
    check(names.count(("aten::add_","torch::autograd::AccumulateGrad")) == 2, "leaf gradient writes")
    check(names.count(("aten::fill_", "aten::sum")) == 1, "nested reduction write")
    return [dict(event=e, parent=p) for e,p in names if p in (node, outer, "PythonDispatchMode",
        "aten::sum", "torch::autograd::AccumulateGrad") or e == "PythonDispatchMode"]


def run(case):
    check(state() == CLEAN and sys.getprofile() is None, "unclean entry")
    cold = case.startswith("cold")
    dtype = torch.bfloat16 if case == "tls_bf16" else torch.float32
    x = ((torch.arange(24, dtype=dtype)-11)/16).view(2,4,3).transpose(1,2).requires_grad_()
    w = torch.tensor([1,-.75,.5,.25], dtype=dtype, requires_grad=True)
    seed = ((torch.arange(24, dtype=dtype)+1)/32).view(2,4,3).transpose(1,2)
    x.grad, w.grad = torch.ones_like(x), torch.ones_like(w)
    mode = Probe(case, (x,w))
    forwards = []

    def body(a, b):
        forwards.append(pd._get_current_dispatch_mode() is mode)
        if case == "cold_write":
            a = a.clone()
            a.add_(0)
        if case == "cold_unpack_error" and len(forwards) > 1:
            # The original weight has four elements. Recompute a broadcastable
            # slice to trigger PyTorch's actual metadata check on first unpack.
            b = b[:1]
        y = a*b
        return y if cold else y.square()

    y = cp.checkpoint(body,x,w,use_reentrant=False)
    node = y.grad_fn if cold else y.grad_fn.next_functions[0][0]
    check(node.name() == "MulBackward0", "fixture changed")
    leaf = []
    def at_leaf(g):
        leaf.append(state())
        mode.trace.append("leaf")
    def fail(*args):
        raise RuntimeError("injected hook error")

    hooks = [node.register_prehook(mode.pre), x.register_hook(at_leaf), w.register_hook(at_leaf)]
    if case == "tls_pre_error":
        hooks.append(node.register_prehook(fail))
    if case == "tls_post_error":
        hooks.append(node.register_hook(fail))
    hooks.append(node.register_hook(mode.post))
    error = None
    failed = case.endswith("error") or case in UNSAFE
    profile = nullcontext() if failed else torch.autograd.profiler.profile(use_kineto=False, record_shapes=True)
    try:
        with profile as rec:
            sys.setprofile(mode.observe_unpacks)
            try:
                y.backward(seed)
            finally:
                sys.setprofile(None)
    except Exception as exc:
        error = dict(kind=type(exc).__name__, text=str(exc).splitlines()[0])
    finally:
        # Real engine cleanup happens outside the skipped posthook. Neither
        # delete an unrelated mode nor attempt a second pop on an empty stack.
        returned = state()
        if pd._get_current_dispatch_mode() is mode and not mode.public:
            check(pd._pop_mode() is mode, "wrong abort owner")
        for handle in reversed(hooks):
            handle.remove()
    result = dict(case=case, dtype=str(dtype), pre=mode.entered, post=mode.posted,
                  state_inside=mode.inside, state_peer=mode.peer[0], state_return=returned,
                  failure=error, trace=mode.trace, ops=mode.ops, visible_writes=mode.writes,
                  forwards_under_mode=forwards, hooks=mode.saved, leaves=leaf,
                  scoped_operations=mode.candidates, operation_active=mode.active)
    check(mode.entered and mode.posted == (not failed), "wrong hook coverage", case)
    check(not mode.active and not mode.saved_depth, "guard or saved hook active")
    check(mode.peer == [dict(stack_depth=0, flags=[mode.public]*3)], "peer flags", case)
    check(returned["stack_depth"] == 0, "engine did not restore TLS",case)
    if case == "context_dispatch_error":
        check(returned["flags"] == [True]*3, "expected public mode flags leak")
    else:
        check(state() == CLEAN, "mode state leaked",case)
    if failed:
        check(error and not leaf, "failure did not abort node",case,error)
        if case == "cold_unpack_error":
            check(error["kind"] == "CheckpointError", error)
        elif case == "pop_inside_dispatch":
            check("empty mode stack" in error["text"],error)
        else:
            check("injected" in error["text"],error)
    else:
        check(error is None and leaf == [CLEAN,CLEAN], "successor state", case,error)
        result["cpu_events"] = inspect_trace(rec, cold)
        g = seed if cold else seed*(2*(x.detach()*w.detach()))
        grad_x, grad_w = g*w.detach(), (g*x.detach()).sum((0,1))
        pairs = [(mode.g_out,g),(mode.g_in[0],grad_x),(mode.g_in[1],grad_w),
                 (x.grad,1+grad_x),(w.grad,1+grad_w)]
        check(all(torch.equal(a,b) for a,b in pairs), "wrong gradient",case)
        result["exact_gradients"] = len(pairs)
        unpack = sum(v["own_mode"] and v["event"] == "call" and v["hook"].endswith(".unpack_hook")
                     for v in mode.saved)
        if case != "control":
            check(unpack == 2, "unpack count",unpack)
            check(mode.ops[-4:] == ["aten.mul.Tensor","aten.mul.Tensor","aten.sum.dim_IntList",
                                    "aten.view.default"], "node suffix", mode.ops)
            check(mode.writes == (["aten.add_.Tensor"] if cold else []), "mutation coverage")
            check(forwards == [False,cold], "warm vs cold replay")
            check(mode.candidates == int(case == "tls_one"), "scope")
        else:
            check(not mode.ops, "control mode")
    if case not in UNSAFE:
        # Subsequent eager autograd on the same CPU thread, even after errors.
        before = len(mode.ops)
        p = torch.tensor(2.0,requires_grad=True)
        (p*p).backward()
        check(p.grad.item() == 4 and len(mode.ops) == before and state() == CLEAN, "second graph")
        result["fresh_graph_ok"] = True
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--isolated",choices=UNSAFE)
    args = ap.parse_args()
    check(torch.__version__ == "2.10.0+cpu", "expected PyTorch 2.10.0+cpu", torch.__version__)
    if args.isolated:
        print(json.dumps(run(args.isolated)))
        return
    entries = [run(case) for case in CASES]
    for case in UNSAFE:
        # The global flags can remain set in this process. Do not repair or reuse it.
        data = subprocess.check_output([sys.executable, "-I", "-B", "-X", "utf8", __file__, "--isolated", case])
        entries.append(json.loads(data))
    report = dict(torch=torch.__version__, python=sys.version.split()[0], cases=entries)
    if args.check:
        check(json.loads(OUT.read_text(encoding="utf-8")) == report, "saved evidence differs")
    else:
        OUT.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("PASS", len(entries), "cases, including",len(UNSAFE),"isolated negative controls")


if __name__ == "__main__":
    main()
