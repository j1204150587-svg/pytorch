"""Verify sibling.json and replay a graph-only selection rule. No torch dependency."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
EXPECTED = {
    "train": "dcae18b9ff4c609c9043bab0d4393142de7f98469bdbee744fd519049bf7e7cc",
    "overlay": "4ad5c8a4a7753aa3f69f8b55df83557879e3c25b65b8c81dc507ce97be0fdf4e",
    "checkpoint": "48fe02bd0b3423f91b9669aacf57000aa60e788e51b94d4c94208d1398c452cd",
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counters(rows, field):
    return dict(sorted(Counter(str(r[field]) for r in rows).items()))


def one(values):
    return values[0] if len(values) == 1 else None


def stores(values):
    return {v[0] for v in values if v and v[0]}


def token_string(values):
    return "|".join("_" if v is None else ".".join(map(str, v)) for v in values)


class Graph:
    def __init__(self, s):
        self.s = s
        self.nodes = s["nodes"]
        self.n = len(self.nodes)
        self.calls = [i for i in s["order"] if i >= 0]
        self.pos = {i: k for k, i in enumerate(self.calls)}
        self.parents = defaultdict(list)
        self.dest = []
        require(self.n > 0 and not s["errors"] and s["removed"] == 2 * self.n, "hook errors")
        require(len(self.pos) == len(self.calls) and self.calls[0] == 0, "duplicate pre or root")
        require(len(s["order"]) == 2 * len(self.calls), "pre/post balance")
        for i, (name, seq, edges, pre, post) in enumerate(self.nodes):
            require(0 <= name < len(s["names"]), ("name", i))
            require((i in self.pos) == (pre is not None) == (post is not None), ("pair", i))
            if pre is not None:
                require(0 <= pre[0] < post[0] < len(s["order"]) and
                        s["order"][pre[0]] == i and s["order"][post[0]] == -1 - i, ("order", i))
                require(pre[1:3] == post[1:3] and len(post[3]) == len(edges), ("arity or task", i))
                for v in pre[3] + post[3]:
                    if v is not None:
                        require(0 <= v[0] <= s["storage_tokens"] and
                                0 <= v[2] < len(s["shapes"]), ("token", i))
            self.dest.append([j for j, slot in edges if j >= 0])
            for out, (j, slot) in enumerate(edges):
                require(-1 <= j < self.n and slot >= 0, ("edge", i, j, slot))
                if j >= 0:
                    self.parents[j].append((i, out, slot))
        for j in self.calls[1:]:
            require(self.parents[j], ("no parent", j))
            for i, out, slot in self.parents[j]:
                require(slot < len(self.pre(j)[3]), ("slot", i, j, slot))
                if i in self.pos:
                    require(self.post(i)[0] < self.pre(j)[0], ("causal order", i, j))

    def pre(self, i):
        return self.nodes[i][3]

    def post(self, i):
        return self.nodes[i][4]

    def name(self, i):
        return self.s["names"][self.nodes[i][0]]

    def layout(self, v):
        return self.s["shapes"][v[2]]

    def size(self, v):
        if not v:
            return 0
        layout = self.layout(v)
        return math.prod(layout[3]) * layout[5]

    def full(self, i):
        return self.pre(i)[3] + self.post(i)[3]

    def viable(self):
        # Build a structural index from static edges only. Do not look at names,
        # tensor sizes, future outputs of pending nodes, or layer positions.
        unary_to_fork = []
        fork_to_leaf = []
        for i, edges in enumerate(self.dest):
            d = one(edges)
            if (d is not None and len(self.dest[d]) == 2 and len(self.parents[d]) == 1
                    and sum(not self.dest[j] for j in self.dest[d]) == 1
                    and len(self.parents[i]) == 1 and self.parents[i][0][2] == 0):
                unary_to_fork.append(i)
            if len(edges) == 2:
                for j in edges:
                    z = one(self.dest[j])
                    if z is not None and not self.dest[z] and len(self.parents[j]) == len(self.parents[z]) == 1:
                        fork_to_leaf.append(i)
                        break
        selected = {}
        for m in fork_to_leaf:
            if m not in self.pos:
                continue
            pre = self.pre(m)
            if not one(pre[3]):
                continue
            pending = []
            for u in unary_to_fork:
                # The replay clock is pre(m). Only consult prior events.
                if u in self.pos and self.pre(u)[0] <= pre[0]:
                    continue
                a, out, slot = self.parents[u][0]
                if a not in self.pos or self.post(a)[0] >= pre[0]:
                    continue
                p = self.post(a)
                value = p[3][out]
                if (not value or not value[0] or value[0] in stores(pre[3])
                        or p[1:3] != pre[1:3] or self.layout(value)[0] != self.layout(pre[3][0])[0]):
                    continue
                pending.append(u)
            if pending:
                newest = max(self.nodes[i][1] for i in pending)
                tied = [i for i in pending if self.nodes[i][1] == newest]
                selected[m] = one(tied), len(pending), len(tied)
        return selected

    def targets(self, cpu):
        pattern = ["MmBackward0" if cpu else "MatmulBackward0", "TBackward0", "AccumulateGrad",
                   "TransposeBackward0", "MulBackward0", "AccumulateGrad"]
        ordered = [self.name(i) for i in self.calls]
        return [self.calls[k:k+6] for k in range(len(ordered)-5) if ordered[k:k+6] == pattern]

    def edge_detail(self, i, out, m, u):
        j, slot = self.nodes[i][2][out]
        src = self.post(i)[3][out]
        dst = self.pre(j)[3][slot] if j in self.pos else None
        incoming = [(a, b) for a, b, c in self.parents[j] if c == slot]
        seen = sorted((self.post(a)[0], a, b) for a, b in incoming if a in self.pos)
        live = [(k, a, b) for k, a, b in seen if self.post(a)[3][b] is not None]
        same_store = bool(src and dst and src[0] and src[0] == dst[0])
        return dict(src=i, out=out, dst=j, slot=slot, src_name=self.name(i), dst_name=self.name(j),
                    src_post=self.post(i)[0], dst_pre=self.pre(j)[0] if j in self.pos else -1,
                    incoming=len(incoming), observed=len(seen), defined=len(live),
                    before_m=sum(k < self.pre(m)[0] for k, _, _ in live),
                    after_u=sum(k > self.pre(u)[0] for k, _, _ in live),
                    later_inputs=sum(k > self.post(i)[0] for k, _, _ in live),
                    first_post=live[0][0] if live else -1, last_post=live[-1][0] if live else -1,
                    sources="|".join(f"{a}.{b}@{k}" for k, a, b in live),
                    src_meta=token_string([src]), dst_meta=token_string([dst]),
                    same_storage=int(same_store), same_view=int(same_store and src[2:] == dst[2:]),
                    same_impl_token=int(same_store and src[1] == dst[1]),
                    src_bytes=self.size(src), dst_bytes=self.size(dst))

    def describe(self, target):
        m, t, w, u, b, l = target
        detail = []
        for a, out, slot in self.parents[u]:
            if a in self.pos:
                detail.append(dict(role="entry", **self.edge_detail(a, out, m, u)))
        for role, i in (("matrix", m), ("weight", t), ("view", u), ("fork", b)):
            for out, (j, _) in enumerate(self.nodes[i][2]):
                if j >= 0:
                    detail.append(dict(role=role, **self.edge_detail(i, out, m, u)))
        entries = [r for r in detail if r["role"] == "entry"]
        views = [r for r in detail if r["role"] == "view" and r["dst"] == b]
        resumed = [r for r in detail if r["role"] == "matrix" and r["dst"] != t]
        fork = [r for r in detail if r["role"] == "fork"]
        seq = self.nodes
        entry = one(entries)
        branch = stores(self.full(u) + self.full(b) + self.full(l))
        matrix = stores(self.full(m) + self.full(t) + self.full(w))
        v = one(self.pre(u)[3])
        p = one(self.post(u)[3])
        producer = entry["src"] if entry else -1
        before = (entry is not None and entry["incoming"] == entry["defined"] == 1
                  and entry["before_m"] == 1 and len(self.parents[u]) == 1)
        all_nodes = set(target) | {r["src"] for r in entries}
        # A view should alias its input. This says nothing about saved tensors.
        view_alias = bool(v and p and v[0] and v[0] == p[0] and v[3:] == p[3:])
        fork_stores = stores(self.post(b)[3])
        exclusive_fork = (len(fork_stores) == len(self.post(b)[3]) == 2
                          and not fork_stores.intersection(stores(self.pre(b)[3])))
        matrix_join = one(resumed)
        linked = (t in self.dest[m] and self.dest[t] == [w] and self.dest[u] == [b] and l in self.dest[b])
        out = dict(m=m, t=t, w=w, u=u, b=b, leaf=l, m_pos=self.pos[m], u_pos=self.pos[u],
                   m_seq=seq[m][1], u_seq=seq[u][1], m_pre=self.pre(m)[0], m_post=self.post(m)[0],
                   u_pre=self.pre(u)[0], u_post=self.post(u)[0], b_pre=self.pre(b)[0], b_post=self.post(b)[0],
                   producer=producer, producer_name=self.name(producer) if producer >= 0 else "",
                   entry_post=entry["src_post"] if entry else -1,
                   gap_before_m=self.pre(m)[0]-entry["src_post"] if entry else -1,
                   ahead_calls=self.pos[m]-self.pos[producer]-1 if entry else -1,
                   pending_calls=self.pos[u]-self.pos[producer]-1 if entry else -1,
                   entry_count=len(self.parents[u]), early_single=int(before),
                   entry_view=int(bool(entry and entry["same_view"])),
                   entry_impl_token=int(bool(entry and entry["same_impl_token"])),
                   entry_bytes=self.size(v), fork_shape="x".join(map(str,self.layout(p)[3])) if p else "",
                   fork_dtype=self.layout(p)[1] if p else "",
                   linked=int(linked), same_task_thread=int(len({tuple(self.pre(i)[1:3]) for i in all_nodes}) == 1),
                   echoes=int(all(self.post(i)[4] for i in all_nodes)),
                   view_alias=int(view_alias), fork_from_view=int(bool(one(views) and views[0]["same_view"]
                                                               and views[0]["incoming"] == 1)),
                   independent_fork_outputs=int(exclusive_fork),
                   fork_late=sum(r["later_inputs"] for r in fork),
                   branch_matrix_overlap=len(branch & matrix),
                   entry_storage_other_uses=sum(v[0] in stores(self.full(i)) for i in
                       self.calls[self.pos[producer]+1:self.pos[u]]) if v and entry else -1,
                   matrix_dst=matrix_join["dst"] if matrix_join else -1,
                   matrix_inputs=matrix_join["defined"] if matrix_join else -1,
                   matrix_late=matrix_join["later_inputs"] if matrix_join else -1,
                   matrix_after_u=matrix_join["after_u"] if matrix_join else -1,
                   matrix_dst_pre=matrix_join["dst_pre"] if matrix_join else -1)
        return out, detail


def analyse_step(s, run="", rank=0, cpu=False):
    g = Graph(s)
    stamp = dict(run=run, rank=rank, step=s["step"])
    choices = g.viable()
    matches = g.targets(cpu)
    labels = {t[0]: t[3] for t in matches}
    hits = [(m, u) for m, (u, n, tied) in choices.items() if u is not None]
    good = sum(labels.get(m) == u for m, u in hits)
    windows, edges, guards, debug = [], [], [], []
    for k, target in enumerate(matches):
        m, _, _, u, _, _ = target
        chosen, n, tied = choices.get(m, (None, 0, 0))
        prefix = dict(**stamp, window=k)
        detail, rows = g.describe(target)
        windows.append(dict(**prefix, **detail, candidates=n, tied=tied, selected=int(chosen == u)))
        edges.extend(dict(**prefix, **row) for row in rows)
    for m, (u, count, ties) in choices.items():
        guards.append(dict(**stamp, m=m, m_name=g.name(m), m_pos=g.pos[m],
                           eligible=count, top_ties=ties, chosen=u, expected=labels.get(m),
                           chosen_name=g.name(u) if u is not None else "",
                           hit=int(u is not None and labels.get(m) == u)))
    expected = 2 if cpu else 56
    if len(matches) != expected or good != expected or len(hits) != good:
        # Keep a compact trace to diagnose unexpected graph forms.
        for m in g.calls:
            if g.name(m) in ("MmBackward0", "MatmulBackward0") or m in choices:
                pos = g.pos[m]
                debug.append(dict(**stamp, m=m, pos=pos,
                                  next8="|".join(f"{i}.{g.name(i)}" for i in g.calls[pos:pos+8])))
    stats = dict(**stamp, nodes=g.n, evaluated=len(g.calls), tasks=len({g.pre(i)[2] for i in g.calls}),
                 threads=len({g.pre(i)[1] for i in g.calls}), storage_tokens=s["storage_tokens"],
                 changed_echo=sum(not g.post(i)[4] for i in g.calls), windows=len(windows),
                 early_single=sum(r["early_single"] for r in windows), proposals=len(hits),
                 hits=good, false_positives=len(hits)-good, misses=len(matches)-good,
                 ambiguous=len(choices)-len(hits))
    return dict(steps=[stats], windows=windows, edges=edges, guards=guards, debug=debug)


def read(path, prefix, rank):
    report = json.loads(path.read_bytes())
    require(report["schema"] == 1 and report["run"] == prefix and
            report["rank"] == rank == report.get("worker") and report["world"] == 2, ("identity", path))
    require(report["completed"] and not report["errors"] and report["warm"] == 2 and
            report["measured"] == 3 and report["global_steps"] == 5 and report["skipped"] == 0 and
            report["python"][:2] == [3, 12] and report["torch"] == "2.10.0+cpu", ("run", path))
    require(report["hashes"] == dict(**EXPECTED, site=digest(BASE / "sitecustomize.py"),
                                     observer=digest(BASE / "sibling_trace.py")), ("source", path))
    require(report["visits"] == [[k, line] for k in range(5) for line in (258, 263)] + [[4, 292]]
            and [s["step"] for s in report["steps"]] == list(range(5)), ("visits", report["visits"]))
    metrics = json.loads(path.with_name("metrics.json").read_bytes())
    require(metrics["profiled"] is False and metrics["steps"] == 3 and metrics["global_steps"] == 5 and
            metrics["skipped_steps"] == 0 and metrics["totals"]["samples"] == 3072, ("metrics", path))
    for s in report["steps"]:
        result = analyse_step(s, prefix, rank)
        require(result["steps"][0]["tasks"] == 1, ("graph tasks", path, s["step"]))
        yield result


def table(rows):
    if not rows:
        return b""
    buf = StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def build(runs):
    all_rows = defaultdict(list)
    sources = {}
    require(len({p.name for p in runs}) == len(runs), "duplicate run")
    for run in runs:
        for rank in (0, 1):
            p = run / f"rank{rank:03d}" / "sibling.json"
            for f in [p, p.with_name("metrics.json")]:
                sources[f.relative_to(run.parent).as_posix()] = digest(f)
            for result in read(p, run.name, rank):
                for key, rows in result.items():
                    all_rows[key].extend(rows)
    steps = all_rows["steps"]
    windows = all_rows["windows"]
    fields = ("producer_name", "fork_shape", "fork_dtype", "gap_before_m", "pending_calls",
              "entry_count", "early_single", "entry_view", "entry_impl_token", "linked",
              "same_task_thread", "echoes", "view_alias", "fork_from_view", "independent_fork_outputs",
              "fork_late", "branch_matrix_overlap", "entry_storage_other_uses", "matrix_inputs",
              "matrix_late", "matrix_after_u", "candidates", "tied", "selected")
    summary = dict(sources=sources, rank_steps=len(steps), expected_windows=len(steps)*56,
                   windows=len(windows), expected_count=all(r["windows"] == 56 for r in steps),
                   totals={k: sum(r[k] for r in steps) for k in
                           ("nodes","evaluated","proposals","hits","misses","false_positives","ambiguous")},
                   distributions={k: counters(windows, k) for k in fields})
    files = {k+".csv": table(v) for k, v in all_rows.items()}
    files["summary.json"] = (json.dumps(summary, indent=2, sort_keys=True)+"\n").encode()
    return summary, files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true", help="Rebuild in memory and byte-compare existing tables")
    args = p.parse_args()
    summary, files = build(args.runs)
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
        require(not any((args.out/k).exists() for k in files), "choose a new --out directory")
    for name, payload in files.items():
        path = args.out / name
        if args.check:
            require(path.read_bytes() == payload, ("changed", path))
        else:
            with path.open("xb") as f:
                f.write(payload)
    print("SIBLING_REPLAY", summary["rank_steps"], summary["windows"], summary["totals"])
    require(summary["expected_count"], "unexpected window count, inspect debug.csv")


if __name__ == "__main__":
    main()
