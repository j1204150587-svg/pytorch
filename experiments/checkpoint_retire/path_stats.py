"""Read-only replay of the second Gather path, pinned to the measured S/U export."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
from math import ceil
from pathlib import Path
from statistics import median
import tarfile
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
PINS = {
    "preview.tgz": "16015a90f04d530d49123ae0cfb187b7bac39b44559da4235d3e887f76679913",
    "refs/traces.sha256": "de0298047f72133efa06a6980889d069e8a919a52c96f4d36ed3991ea2bc0779",
    "l2/replay/links.csv": "7396a41cab77c7e67e7970b2e963c1b3d9863f4096305901f8713ef123164b4f",
    "l2/replay/events.csv": "59e6ea5072d220667a1cade43347c6620fabbbbdef7da4e34f7db9adc7b9bc87",
}
RUNS, DEVICES, STEPS = ("ds", "du", "d2u", "d2s"), (6, 7), (4, 5, 6)
ROLES = ("inverse", "join2_record", "join2", "gather2")
CPU = ("aten::scatter_", "aten::index_select", "aten::record_stream",
       "Event::record", "Event::wait", "PythonDispatchMode", "PythonSubclass",
       "aclnnIndexSelect", "ranking_forward_and_loss")
ACL = "AscendCL@aclnnIndexSelect"
HOST = "AscendCL@aclrtLaunchKernelWithHostArgs"
WORK = ACL + "GetWorkspaceSize"
FILES = ("trace_view.json", "kernel_details.csv", "step_trace_time.csv")


def require(ok, *details):
    if not ok:
        raise ValueError(details)


def exactly(items, *details):
    values = list(items)
    require(len(values) == 1, *details, len(values))
    return values[0]


def ns(value):
    return round(Decimal(str(value)) * 1000)


class Span(NamedTuple):
    a: int
    b: int
    tid: int
    name: str

    @property
    def dt(self):
        return self.b - self.a

    def contains(self, other):
        return self.tid == other.tid and self.a <= other.a and other.b <= self.b


def verify(root):
    for rel, expected in PINS.items():
        digest = sha256()
        with (root / rel).open("rb") as fp:
            for chunk in iter(lambda: fp.read(1 << 20), b""):
                digest.update(chunk)
        require(digest.hexdigest() == expected, rel, digest.hexdigest())


def exports(root):
    manifest = (root / "refs/traces.sha256").read_text("utf-8-sig").splitlines()
    hashes = {}
    wanted = {(run, rank, name) for run in RUNS for rank in ("rank000", "rank001")
              for name in FILES}
    for line in manifest:
        digest, member = line.split("  ", 1)
        member = member.removeprefix("./")
        parts = member.split("/")
        wanted.remove((parts[0], parts[1], parts[-1]))
        hashes[member] = digest
    require(not wanted and len(hashes) == 24, "manifest", wanted)
    with tarfile.open(root / "preview.tgz", "r|gz") as tf:
        for item in tf:
            name = item.name.removeprefix("./")
            require(item.isfile() and name in hashes, "unexpected input", name)
            raw = tf.extractfile(item).read()
            require(sha256(raw).hexdigest() == hashes.pop(name), "member digest", name)
            if name.endswith("trace_view.json"):
                run, rank = name.split("/")[:2]
                yield run, 6 + int(rank[-1]), raw
            del raw
    require(not hashes, "missing input", sorted(hashes))


def read_links(root):
    frames = defaultdict(dict)
    for f in ("links", "events"):
        with (root / f"l2/replay/{f}.csv").open(encoding="utf-8-sig", newline="") as fp:
            for row in csv.DictReader(fp):
                role = row["role"]
                if role not in ROLES:
                    continue
                key = (row["run"], int(row["device"]), int(row["step"]), int(row["frame"]))
                require(role not in frames[key], "duplicate link", key, role)
                frames[key][role] = row
    require(set(frames) == {(r, d, s, i) for r in RUNS for d in DEVICES
                            for s in STEPS for i in range(28)}, "frame coverage")
    require(all(set(f) == set(ROLES) for f in frames.values()), "missing role")
    return frames


def parse(blob, links):
    """Independently match physical task, connection_id and correlation_id."""
    cids = {int(r["cid"]) for k in links.values() for r in k.values()}
    conns = {int(r["connection"]) for k in links.values() for r in k.values()}
    require(len(cids) == len(conns) == 336, "non-unique queue or API")
    events = json.loads(blob)
    if isinstance(events, dict):
        events = events["traceEvents"]
    pid = {x["pid"]: x["args"]["name"] for x in events if x.get("name") == "process_name"}
    role_spans, cpu, ordinal, queue = {}, defaultdict(list), {}, []
    consumers = defaultdict(list)
    for e in events:
        if e.get("ph") != "X":
            continue
        name, cat, args = e["name"], e.get("cat"), e.get("args") or {}
        proc, tid = pid[e["pid"]], int(e["tid"])
        label = None
        if cat in ("enqueue", "dequeue"):
            cid = int(args["correlation_id"])
            if cat == "enqueue":
                queue.append((cid, name))
            else:
                start = ns(e["ts"])
                consumers[tid].append(Span(start, start + ns(e["dur"]), tid, name))
            if cid not in cids:
                continue
            label = cat, cid
        elif cat == "cpu_op":
            if name not in CPU and not name.startswith("ProfilerStep#"):
                continue
        elif proc in ("CANN", "Ascend Hardware"):
            conn = int(args.get("connection_id", -1))
            if conn in conns:
                label = proc, conn
                if proc == "Ascend Hardware":
                    require(tid == args["Physic Stream Id"], "physical lane", e)
                    label += (int(args["Task Id"]),)
            elif proc != "CANN" or name not in (ACL, HOST, WORK):
                continue
        else:
            continue
        a = ns(e["ts"])
        span = Span(a, a + ns(e["dur"]), tid, name)
        if label is None:
            cpu[name].append(span)
        else:
            require(label not in role_spans, "duplicate trace key", label)
            role_spans[label] = span
    index = 0
    for cid, name in sorted(queue):
        require(cid not in ordinal, "duplicate queue ID", cid)
        ordinal[cid] = index
        index += int(not name.endswith("_event"))
    require(len(role_spans) == 4 * 336, "missing trace spans", len(role_spans))
    services = {}
    for tid, items in consumers.items():
        items.sort()
        require(all(x.b <= y.a for x, y in zip(items, items[1:])), "overlapping consumer services", tid)
        services[tid] = ([x.a for x in items], items)
    return role_spans, cpu, ordinal, services


def checked_span(tag, row, spans, ordinal):
    cid, conn, task = (int(row[k]) for k in ("cid", "connection", "task"))
    q, pop = spans["enqueue", cid], spans["dequeue", cid]
    api, kernel = spans["CANN", conn], spans["Ascend Hardware", conn, task]
    require(q.name == row["queue"] and pop.name == q.name.replace("Enqueue@", "Dequeue@")
            and api.name == row["api"] and kernel.name == row["name"]
            and ordinal[cid] == int(row["slot"]), tag, row["role"], "entry")
    require(pop.contains(api), tag, "API outside service")
    for span, fields in ((q, ("enqueue_ns", "enqueue_end_ns", "producer")),
                         (pop, ("dequeue_ns", "dequeue_end_ns", "consumer")),
                         (api, ("api_ns", "api_end_ns", "consumer")),
                         (kernel, ("start_ns", "end_ns", "stream"))):
        require(span[:3] == tuple(int(row[k]) for k in fields), tag, row["role"], fields, span)
    for k, v in (("enqueue_us", q.dt), ("signed_wait_us", pop.a-q.b),
                 ("service_us", pop.dt), ("api_us", api.dt),
                 ("dequeue_lead_us", kernel.a-pop.b), ("hardware_us", kernel.dt)):
        require(ns(row[k]) == v, tag, row["role"], k)
    return q, pop, api, kernel


def frame(tag, group, trace, tails):
    spans, cpu, ordinal, services = trace
    parts = [checked_span(tag, group[role], spans, ordinal) for role in ROLES]
    (inv, _, _, _), (rec, _, _, _), (wait, _, _, _), (q, pop, node, hw) = parts
    require(inv.tid == rec.tid == wait.tid == q.tid and
            inv.b <= rec.a <= rec.b <= wait.a <= wait.b <= q.a, tag, "handoff order")
    require(q.name == "Enqueue@aclnnIndexSelect" and node.name == "Node@launch" and
            hw.name == "aclnnIndexSelect_GatherV3AiCore_GatherV3", tag, "task type")
    def covers(name, span):
        return [x for x in cpu[name] if x.contains(span)]
    def enclosing(name, span):
        return exactly(covers(name, span), tag, name)
    call = covers("aten::index_select", q)
    outer = max(call, key=lambda x: x.dt)
    require(all(outer.contains(x) for x in call), tag, "ambiguous outer scope")
    prev = max(covers("aten::scatter_", inv), key=lambda x: x.dt)
    forward = enclosing("ranking_forward_and_loss", outer)
    require(forward.contains(prev) and prev.b <= outer.a, tag, "previous scope")
    enclosing(f"ProfilerStep#{tag[2]-1}", forward)
    rec_scope = enclosing("Event::record", rec)
    wait_scope = enclosing("Event::wait", wait)
    producer = enclosing("aclnnIndexSelect", q)
    regs = [x for x in cpu["aten::record_stream"] if x.tid == q.tid and wait.b <= x.a < q.a]
    ws = [x for x in cpu[WORK] if x.tid == q.tid and outer.a <= x.a <= x.b <= q.a]
    mode = covers("PythonDispatchMode", q)
    subclass = covers("PythonSubclass", q)
    acl = enclosing(ACL, node)
    host = exactly((x for x in cpu[HOST] if node.contains(x)), tag, HOST)
    require(pop.contains(acl) and outer.contains(producer), tag, "nested API")
    require(prev.b <= rec_scope.a and rec_scope.b <= wait_scope.a and wait_scope.b <= q.a,
            tag, "handoff coverage")
    run, device, step, index = tag
    if pop.a - q.b >= 1_000_000:
        # All preceding dequeue scopes on this exact consumer in the signed
        # queue interval. Include a partially processed head, if present.
        starts, items = services[pop.tid]
        prior = items[max(0, bisect_left(starts, q.b) - 1):bisect_left(starts, pop.a)]
        clips = [(min(s.b, pop.a) - max(s.a, q.b), s.name)
                 for s in prior if s.b > q.b]
        busy = sum(n for n, name in clips)
        longest, operation = max(clips, default=(0, ""))
        length = pop.a - q.b
        require(0 <= busy <= length, tag, "bad service overlap")
        tails.append(dict(run=run,device=device,step=step,frame=index,
            cid=group["gather2"]["cid"],consumer=pop.tid,queue_ms=length/1e6,
            preceding_dequeues=len(clips),busy_ms=busy/1e6,gap_ms=(length-busy)/1e6,
            busy_pct=round(busy/length*100,5),longest=operation,longest_ms=longest/1e6,
            own_service_us=pop.dt/1000,own_hostargs_us=host.dt/1000,
            lead_ms=(hw.a-pop.b)/1e6))
    evidence = dict(run=run, device=device, step=step, frame=index,
        cid=group["gather2"]["cid"], connection=group["gather2"]["connection"],
        producer=q.tid, consumer=pop.tid, stream=hw.tid, task=group["gather2"]["task"],
        prev_end_ns=prev.b, outer_start_ns=outer.a, outer_end_ns=outer.b,
        record_start_ns=rec_scope.a, record_end_ns=rec_scope.b,
        wait_start_ns=wait_scope.a, wait_end_ns=wait_scope.b,
        enqueue_ns=q.a, enqueue_end_ns=q.b, dequeue_ns=pop.a, dequeue_end_ns=pop.b,
        api_ns=node.a, api_end_ns=node.b, hw_start_ns=hw.a,
        join_record_inside=int(outer.contains(rec_scope)), join_wait_inside=int(outer.contains(wait_scope)),
        record_streams=len(regs), registrations_inside=sum(outer.contains(x) for x in regs),
        index_scopes=len(call), dispatch_scopes=len(mode), subclass_scopes=len(subclass),
        workspace_scopes=len(ws))
    # Parent and child intervals overlap. Only the checked partitions below are additive.
    values = dict(outer=outer.dt, producer_pre=q.a-outer.a, producer_post=outer.b-q.b,
        prev_to_outer=outer.a-prev.b, prev_to_enqueue=q.a-prev.b,
        outer_to_record=rec_scope.a-outer.a, record_wait_span=wait_scope.b-rec_scope.a,
        wait_to_enqueue=q.a-wait_scope.b, record_stream=sum(x.dt for x in regs),
        producer_call=producer.dt, workspace=sum(x.dt for x in ws),
        enqueue=q.dt, signed_queue=pop.a-q.b, consumer=pop.dt,
        consumer_pre_node=node.a-pop.a, node=node.dt, consumer_post_node=pop.b-node.b,
        aclnn=acl.dt, hostargs=host.dt, outer_to_dequeue_end=pop.b-outer.a,
        device_lead=hw.a-pop.b, hardware=hw.dt)
    require(values["outer_to_record"] + values["record_wait_span"] + values["wait_to_enqueue"]
            == values["producer_pre"] and
            values["producer_pre"] + values["enqueue"] + values["producer_post"] == values["outer"]
            and values["producer_pre"] + values["enqueue"] + values["signed_queue"] +
            values["consumer"] == values["outer_to_dequeue_end"], tag, "timing identity")
    return evidence, values


def collect(root):
    verify(root)
    frames = read_links(root)
    records, tails = [], []
    for run, device, raw in exports(root):
        items = {k:v for k,v in frames.items() if k[:2] == (run, device)}
        trace = parse(raw, items)
        del raw
        for tag, group in sorted(items.items()):
            records.append(frame(tag, group, trace, tails))
        print(run, device, "validated", len(items), "frames", flush=True)
        del trace
    require(len(records) == 672, "missing frames")
    return records, tails


def quantiles(values):
    ordered = sorted(values)
    n = len(ordered)
    return dict(n=n, mean_us=round(sum(ordered)/n/1000, 6), min_us=ordered[0]/1000,
        p50_us=median(ordered)/1000, p95_us=ordered[ceil(.95*n)-1]/1000,
        p99_us=ordered[ceil(.99*n)-1]/1000, max_us=ordered[-1]/1000)


def tables(records, tails):
    rows, steps, distributions, pairs = [], [], [], []
    metrics = tuple(records[0][1])
    for meta, values in records:
        rows.append(dict(**meta, **{k+"_us": v/1000 for k,v in values.items()}))
    def summarize(run, device, step, group):
        for key in metrics:
            values = [v[key] for m,v in group]
            per_step = "" if key == "device_lead" else round(sum(values)*28/len(values)/1e6, 6)
            distributions.append(dict(run=run, device=device, step=step, metric=key,
                                      **quantiles(values), ms_per_step=per_step))
    for device in DEVICES:
        for run in RUNS:
            data = [(m,v) for m,v in records if m["device"]==device and m["run"]==run]
            require(len(data)==84, run, device)
            summarize(run, device, "all", data)
            for step in STEPS:
                chunk = [(m,v) for m,v in data if m["step"] == step]
                require(len(chunk) == 28, run, device, step)
                summarize(run, device, step, chunk)
                counters = ("join_record_inside", "join_wait_inside", "record_streams",
                            "registrations_inside", "index_scopes", "dispatch_scopes",
                            "subclass_scopes", "workspace_scopes")
                steps.append(dict(run=run,device=device,step=step,n=len(chunk),
                    **{key:sum(m[key] for m,v in chunk) for key in counters},
                    **{key+"_ms":sum(v[key] for m,v in chunk)/1e6
                       for key in metrics if key != "device_lead"},
                    lead_min_ms=min(v["device_lead"] for m,v in chunk)/1e6,
                    lead_p50_ms=median(v["device_lead"] for m,v in chunk)/1e6))
        for arm in ("s","u"):
            group = [(m,v) for m,v in records if m["device"]==device and m["run"].endswith(arm)]
            summarize(arm.upper(), device, "all", group)
        for order, left, right in (("SU","ds","du"),("US","d2s","d2u")):
            row = dict(order=order, device=device)
            for key in metrics:
                if key == "device_lead":
                    continue
                sums = [sum(v[key] for m,v in records if m["device"] == device and m["run"]==run)
                        for run in (left,right)]
                row[key+"_saved_ms"] = round((sums[0]-sums[1])/3e6, 6)
            pairs.append(row)
    compact = [r for r in distributions if r["run"] in ("S","U") and r["metric"] in
               ("outer","producer_pre","prev_to_enqueue","record_wait_span","enqueue",
                "signed_queue","consumer","aclnn","node","hostargs","device_lead")]
    return dict(frames=rows, steps=steps, distributions=distributions, pairs=pairs,
                compact=compact, tails=tails)


def emit(data, check):
    out = HERE/"path_stats"
    if not check:
        out.mkdir(exist_ok=True)
    files = {}
    for stem, rows in data.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        files[stem+".csv"] = buf.getvalue().encode()
    files["results.sha256"] = "".join(f"{sha256(data).hexdigest()}  {name}\n"
                                       for name,data in files.items() if name != "tails.csv").encode()
    files["tails.sha256"] = (sha256(files["tails.csv"]).hexdigest()+"  tails.csv\n").encode()
    for name, data in files.items():
        dest = out/name
        if check or dest.exists():
            require(dest.read_bytes() == data, name, "different output")
        else:
            with dest.open("xb") as fp:
                fp.write(data)
    print("RETIRE_PATH_OK", 672, "frames", "checked" if check else "replayed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    emit(tables(*collect(options.source)), options.check)
