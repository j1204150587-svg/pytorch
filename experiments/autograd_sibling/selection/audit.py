"""Offline audit for a delayed ready sibling. Never imports a runner or launches a kernel."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
import tarfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "Qwen3-MoE-Infra67-private"
ARCHIVE = "dc71b6b88a35e653d45d1b2f2b767ddb565a5156f836d0186d9b3f34f9c4bda0"
MANIFEST = "1c8107d09996d635f12fd8ccde6cd68ff4dc99f9f9440b9db43b2b6b5de5e7e4"
EVAL = "autograd::engine::evaluate_function: "
API = {"AscendCL@aclrtLaunchKernelWithHostArgs", "Runtime@KernelLaunchWithHandle",
       "AscendCL@aclrtMemcpyAsync", "Node@launch"}
VECTORS = ("Transpose Mul Transpose Mul ReduceSum Cast Mul Mul ReduceSum Mul Pows "
           "Mul BroadcastTo RealDiv TensorMove Mul Mul Add Cast").split()
EXPECTED = (["Transpose", "MatMulV3", "MatMulV3", "Transpose"] + VECTORS +
            ["MatMulV3", "MatMulV3", "Add", "Transpose"] + VECTORS +
            ["MatMulV3", "MatMulV3", "Add", "Transpose"])
TARGETS = (("V_K", 97, 100, 84), ("K_Q", 119, 123, 95))
MAIN = 47


def check(test, *description):
    if not test:
        raise ValueError(description)


def audit_files():
    archive = DATA / "preview.tgz"
    manifest = (DATA / "refs/traces.sha256").read_bytes()
    check(hashlib.sha256(manifest).hexdigest() == MANIFEST, "manifest digest")
    with archive.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == ARCHIVE, "archive digest")
    hashes = {p: h for h, p in (line.split("  ", 1) for line in manifest.decode().splitlines())}
    check(len(hashes) == 24, "expected 24 profiled files")
    pending = defaultdict(dict)
    with tarfile.open(archive, "r|gz", bufsize=1024*1024) as tf:
        for member in tf:
            name = member.name
            parts = name.split("/")
            label = (parts[0], 6 + int(parts[1].removeprefix("rank")))
            raw = tf.extractfile(member).read()
            check(hashlib.sha256(raw).hexdigest() == hashes.pop(name), name)
            pending[label][parts[-1]] = raw
            if len(pending[label]) == 3:
                yield *label, pending.pop(label)
    check(not pending and not hashes, "incomplete")


def ns(val):
    return round(Decimal(str(val))*1000)


def start(x):
    return ns(x["ts"])


def end(x):
    return start(x) + ns(x["dur"])


class Host:
    def __init__(self, raw):
        d = json.loads(raw)
        if isinstance(d, dict):
            d = d["traceEvents"]
        pid = {x["pid"]:x["args"]["name"] for x in d if x.get("name") == "process_name"}
        self.hw, self.api, self.eq = {}, {}, {}
        self.dq, self.nodes, self.aten, self.inner = [], [], [], []
        self.fwd = defaultdict(list)
        for x in d:
            if x.get("ph") != "X":
                continue
            name, args, cat = x["name"], x.get("args") or {}, x.get("cat")
            proc = pid[x["pid"]]
            if proc == "Ascend Hardware" and x["tid"] == MAIN:
                ident = start(x), int(args["Task Id"])
                check(ident not in self.hw, "duplicate hardware")
                self.hw[ident] = x
            elif proc == "CANN" and name in API:
                check(args["connection_id"] not in self.api, "duplicate CANN")
                self.api[args["connection_id"]] = x
            elif cat == "enqueue":
                key = int(args["correlation_id"])
                check(key not in self.eq, "duplicate enqueue")
                self.eq[key] = x
            elif cat == "dequeue":
                self.dq.append(x)
            elif cat == "cpu_op" and name.startswith(EVAL):
                self.nodes.append(x)
            elif cat == "cpu_op" and name.startswith("aten::"):
                self.aten.append(x)
                if x["tid"] == x["pid"] and args.get("Sequence number",-1) >= 0:
                    self.fwd[args["Sequence number"]].append(x)
            elif cat == "cpu_op" and name in ("TransposeBackward0", "MulBackward0", "MatmulBackward0"):
                self.inner.append(x)
        for group in (self.nodes, self.dq, self.aten, self.inner):
            group.sort(key=start)
        self.ii = [start(x) for x in self.inner]
        self.ss, self.dd, self.aa = ([start(x) for x in g] for g in (self.nodes, self.dq, self.aten))
        for g in (self.nodes, self.dq):
            check(len({x["tid"] for x in g}) == 1, "multiple workers")
            check(all(end(x) <= start(y) + 1 for x, y in zip(g, g[1:])), "nested worker scopes")

    def node_info(self, ix, original):
        node = self.nodes[ix]
        start_ns, end_ns = start(node), end(node)
        inner, = [x for x in self.inner[bisect_left(self.ii, start_ns):bisect_left(self.ii, end_ns)]
                  if x["tid"] == node["tid"] and end(x) <= end_ns+1]
        check(inner["name"] == node["name"].removeprefix(EVAL), "scope")
        seq = inner["args"]["Sequence number"]
        fwd, = self.fwd[seq]
        check(fwd["name"] == original and end(fwd) < start_ns, "forward signature")
        ops = tuple(x["name"] for x in self.aten[bisect_left(self.aa,start_ns):bisect_left(self.aa,end_ns)]
                    if x["tid"] == node["tid"])
        return seq, end(inner), ops

    def bind(self, r):
        h = self.hw[r["a"], int(r["Task ID"])]
        check(h["name"] == r["Name"] and abs(end(h) - r["b"]) <= 1, "kernel mismatch")
        api = self.api[h["args"]["connection_id"]]
        dq = self.dq[bisect_right(self.dd, start(api)) - 1]
        check(dq["tid"] == api["tid"] and start(dq) <= start(api) <= end(api) <= end(dq)+1, "dq")
        key = int(dq["args"]["correlation_id"])
        eq = self.eq[key]
        check(eq["name"].replace("Enqueue@", "Dequeue@") == dq["name"], "queue mismatch")
        ix = bisect_right(self.ss, start(eq)) - 1
        s = self.nodes[ix]
        check(eq["tid"] == s["tid"] and start(s) <= start(eq) <= end(eq) <= end(s)+1, "node")
        ops = [x["name"] for x in self.aten[bisect_left(self.aa, start(s)):bisect_right(self.aa, start(eq))]
               if x["tid"] == eq["tid"] and end(eq) <= end(x)+1]
        return dict(index=ix, node=s["name"].removeprefix(EVAL), aten=">".join(ops),
                    queue=key, enqueue_ns=start(eq), api_end_ns=end(api), api=api["name"])

    def events(self, lo, hi):
        return [self.eq[k]["name"] for k in range(lo+1, hi)]


def coverage(rows, lo, hi):
    total, t = 0, lo
    for r in rows:
        if r["a"] >= hi:
            break
        total += max(0, min(r["b"], hi) - max(t, r["a"]))
        t = max(t, r["b"])
    return total


def group_csv(raw, device):
    by_step = defaultdict(list)
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        if r["Name"].startswith("hcom_"):
            continue
        check(int(r["Device_id"]) == device, "device")
        r["a"] = ns(r["Start Time(us)"])
        r["dt"] = ns(r["Duration(us)"])
        r["b"] = r["a"] + r["dt"]
        by_step[int(r["Step Id"])+1].append(r)
    check(sorted(by_step) == [4, 5, 6], "steps")
    return by_step


def run_leg(run, device, files, frames, signatures):
    host = Host(files["trace_view.json"])
    for step, rows in sorted(group_csv(files["kernel_details.csv"], device).items()):
        rows.sort(key=lambda r:r["a"])
        main = [r for r in rows if int(r["Stream ID"]) == MAIN]
        aux = [r for r in rows if int(r["Stream ID"]) != MAIN]
        check(all(r["b"] <= s["a"]+1 for r,s in zip(main,main[1:])), "main overlap")
        gmm = [i for i,r in enumerate(main) if r["Type"] == "GroupedMatmul"]
        check(len(gmm) == 168, "GMM count")
        for j, k in enumerate(gmm[56::4]):
            z = main[k:k+146]
            check([r["Type"] for r in z[96:146]] == EXPECTED, "sequence")
            ids = dict(run=run, arm=run[-1].upper(), card=device, step=step, backward_index=j)
            binds = {i:host.bind(z[i]) for i in (84,95,*range(96,146))}
            for i,b in binds.items():
                r = z[i]
                signatures[i][(r["Type"], r["Input Shapes"].strip('"'), r["Output Shapes"].strip('"'),
                               r["Accelerator Core"],r["Block Num"],r["Mix Block Num"],
                               b["node"],b["aten"],b["api"])] += 1
            for label, m, v, p in TARGETS:
                matrix, first, chain = z[m:m+2], z[v:v+5], z[v:v+19]
                dw, dx = matrix
                b0 = binds[v]
                check(binds[p]["node"] == "MulBackward0" and binds[p]["aten"] == "aten::add_", "parent")
                check(binds[m]["node"] == "MatmulBackward0" and binds[m]["index"] == binds[m+1]["index"], "matmul")
                check(binds[v-1]["node"] == "torch::autograd::AccumulateGrad", "leaf")
                check(host.nodes[b0["index"]-1]["name"] == EVAL+"TransposeBackward0", "metadata parent")
                check(b0["node"] == "MulBackward0" and b0["index"] == binds[v+4]["index"], "single node")
                check(host.nodes[b0["index"]+1]["name"] == EVAL+"torch::autograd::AccumulateGrad", "join")
                check(binds[121]["node"] == binds[144]["node"] == "MatmulBackward0"
                      and binds[121]["aten"] == binds[144]["aten"] == "aten::add_", "accumulation")
                check([r["Accelerator Core"] for r in matrix] == ["MIX_AIC","AI_CORE"]
                      and dw["Mix Block Num"] == "40", "matrix resources")
                check(all(r["Accelerator Core"] in ("MIX_AIV", "AI_VECTOR_CORE") for r in chain), "vector resources")
                names = host.events(binds[v-1]["queue"],binds[v+5]["queue"])
                non_ops = [x for x in names if x.endswith("_event")]
                mseq, _, _ = host.node_info(binds[m]["index"], "aten::matmul")
                vseq, vend, vops = host.node_info(b0["index"], "aten::mul")
                tseq, _, tops = host.node_info(b0["index"] - 1, "aten::transpose")
                check(tops == ("aten::transpose","aten::as_strided"), "view ops",tops)
                check(vops == ("aten::record_stream","aten::record_stream","aten::mul","aten::mul",
                               "aten::sum","aten::view"), "first vector ops",vops)
                check(vseq < tseq < mseq, "forward order")
                check(binds[v+3]["enqueue_ns"] < vend <= binds[v+4]["enqueue_ns"], "Node.apply scope")
                dt = lambda rs: sum(r["dt"] for r in rs)
                full = min(dt(matrix),dt(chain))
                early = min(dt(matrix),dt(first))
                check(all(binds[i]["api_end_ns"] < dw["a"] for i in range(v,v+5)), "producer late")
                low = dw["a"]
                frames.append(dict(**ids, branch=label, origin_task=z[0]["Task ID"],
                    matrix_seq=mseq, mul_seq=vseq, view_seq=tseq,
                    possible_input_task=z[p]["Task ID"], possible_input_end_ns=z[p]["b"],
                    matrix_task=dw["Task ID"], vector_task=z[v]["Task ID"], vector_enqueue=b0["queue"],
                    matrix_start_ns=low, dx_end_ns=dx["b"], vector_start_ns=z[v]["a"],
                    vector_end_ns=z[v+4]["b"], final_api_end_ns=binds[v+4]["api_end_ns"],
                    api_lead_ns=low - max(binds[i]["api_end_ns"] for i in range(v,v+5)),
                    vector_records=non_ops.count("Enqueue@record_event"), vector_waits=non_ops.count("Enqueue@wait_event"),
                    dw_ns=dw["dt"], dx_ns=dx["dt"], matrix_ns=dt(matrix), first_ns=dt(first),
                    chain_ns=dt(chain), prevector_tail_ns=dt(z[m+2:v]), one_node_ns=early,
                    apply_ns=min(dt(matrix), dt(first[:4])), long_ns=full,
                    dx_only_ns=min(dx["dt"],dt(first)),
                    aux_matrix_ns=coverage(aux,low,dx["b"]),
                    aux_span_ns=coverage(aux,low,z[v+4]["b"]),
                    dw_aiv_ns=ns(dw["aiv_time(us)"]), dw_vec_ns=ns(dw["aiv_vec_time(us)"]),
                    dx_aic_ns=ns(dx["aicore_time(us)"]), dx_mac_ns=ns(dx["aic_mac_time(us)"])))
    print(run, device, "ok", flush=True)


def aggregate(frames):
    by_step = defaultdict(list)
    for r in frames:
        by_step[r["run"],r["arm"],r["card"],r["step"]].append(r)
    steps, summary, sensitivity = [], [], []
    sums = "dw dx matrix first chain prevector_tail one_node apply long dx_only aux_matrix aux_span dw_aiv dw_vec dx_aic dx_mac".split()
    for (run,arm,card,step), rows in sorted(by_step.items()):
        check(len(rows) == 56, "missing frame")
        steps.append(dict(run=run,arm=arm,card=card,step=step,
            nodes=len(rows), vector_records=sum(r["vector_records"] for r in rows),
            vector_waits=sum(r["vector_waits"] for r in rows),
            min_api_lead_ms=min(r["api_lead_ns"] for r in rows)/1e6,
            loss_budget_ms=sum(r["one_node_ns"] for r in rows)/1e6-40,
            **{k+"_ms":sum(r[k+"_ns"] for r in rows)/1e6 for k in sums}))
    groups = defaultdict(list)
    for r in steps:
        groups[r["run"],r["arm"],r["card"]].append(r)
    for (run,arm,card), rows in sorted(groups.items()):
        check(len(rows) == 3, "missing step")
        summary.append(dict(run=run,arm=arm,card=card,steps=len(rows),
           **{k:round(mean(r[k] for r in rows),6) for k in rows[0] if k not in ("run","arm","card","step","min_api_lead_ms")},
           min_api_lead_ms=min(r["min_api_lead_ms"] for r in rows)))
        xs = [x for x in frames if x["run"] == run and x["card"] == card]
        check(len(xs) == 168, "sensitivity denominator")
        for pct in (0, 5, 10, 15, 20, 30):
            for cost in (0, 50):
                def model(x):
                    M, F = x["matrix_ns"], x["first_ns"]
                    return M + F - max(M, F)*(1+pct/100) - cost*1000
                sensitivity.append(dict(run=run,card=card,penalty_percent=pct,
                    wait_per_window_us=cost,
                    local_model_ms=round(sum(map(model,xs))/3e6,6)))
    return steps, summary, sensitivity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    frames, signatures = [], defaultdict(Counter)
    for run, device, files in audit_files():
        run_leg(run,device,files,frames,signatures)
    check(len(frames) == 1344, "frame count")
    check(all(sum(s.values()) == 672 for s in signatures.values()), "signature coverage")
    sig = [dict(offset=i, type=t, inputs=ins, outputs=outs, unit=u, blocks=n, mix=m, node=h, aten=a, api=api, count=c)
           for i in sorted(signatures) for (t,ins,outs,u,n,m,h,a,api),c in signatures[i].most_common()]
    steps, summary, sensitivity = aggregate(frames)
    for name, rows in (("windows", frames),("signatures",sig),("steps",steps),("summary",summary),("sensitivity",sensitivity)):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        path = ROOT / (name+".csv")
        if args.check:
            check(path.read_text(encoding="utf-8") == buf.getvalue(), "result mismatch", name)
        else:
            path.write_bytes(buf.getvalue().encode())
        print(path.name, len(rows))


if __name__ == "__main__":
    main()
