"""Step attribution from producer correlation to CANN launches and physical streams."""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json

from producer import ACL, Stamp, STEPS, need, ns

# Each physical task is assigned to the enqueue's step, even across a ProfilerStep boundary.
EVENT = {"AscendCL@aclrtRecordEvent":"EVENT_RECORD", "AscendCL@aclrtStreamWaitEvent":"EVENT_WAIT"}
API = {
    ACL:"hostargs", "Runtime@KernelLaunchWithHandle":"handle", "AscendCL@aclrtMemcpyAsync":"memcpy",
    "Node@launch":"node", "AscendCL@aclrtReduceAsync":"reduce",
    "AscendCL@aclrtRecordNotify":"record_notify", "AscendCL@aclrtWaitAndResetNotify":"wait_notify",
    "AscendCL@aclnnInplaceCopy":"copy_api",
    "AscendCL@aclrtRecordEvent":"record", "AscendCL@aclrtStreamWaitEvent":"wait",
}
PROFILE = {"PROFILING_ENABLE", "PLACE_HOLDER_SQE", "PROFILING_DISABLE"}
DESTROY = "Enqueue@destroy_event"


def fingerprint(seq):
    return sha256(json.dumps(seq, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


class Submissions:
    def __init__(self):
        self.eq, self.pops, self.apis = {}, [], []
        self.hw = defaultdict(list)

    def ingest(self, x, pid):
        n, cat = x["name"], x.get("cat")
        device = pid == "Ascend Hardware"
        if not device and cat not in ("enqueue", "dequeue") and (pid != "CANN" or n not in API):
            return
        v = x["args"]
        t = ns(x["ts"])
        if device:
            self.hw[x["tid"]].append((t, v.get("connection_id", -1), n,
                v["Task Type"], v.get("size(B)"), v.get("operation")))
            return
        s = Stamp(t, t+ns(x["dur"]), x["tid"], n, v.get("correlation_id", v.get("connection_id", -1)))
        if cat == "enqueue":
            need(s.key not in self.eq, "duplicate enqueue", s)
            self.eq[s.key] = s
        elif cat == "dequeue":
            self.pops.append(s)
        else:
            self.apis.append(s)

    def finish(self, run, device, steps, out):
        self.pops.sort()
        starts = [p.a for p in self.pops]
        need(len({p.tid for p in self.pops}) == 1, "expected one task consumer")
        group, pos = {}, {}
        profile = Counter()
        slots, calls, records, flows = [defaultdict(list) for _ in range(4)]
        count, physical = defaultdict(Counter), defaultdict(list)
        for key, q in sorted(self.eq.items()):
            step = next((i for i,s in zip(STEPS,steps) if s.a <= q.a < s.b), None)
            need(step, run, device, "outside profiler", q)
            group[key] = step
            count[step]["raw_queue"] += 1
            if q.name == DESTROY:
                count[step]["destroy"] += 1
                continue
            pos[key] = len(slots[step])
            slots[step].append(q.name)
            if not q.name.endswith("_event"):
                count[step]["non_event"] += 1
        nodes = {}
        for api in sorted(self.apis):
            pop = self.pops[bisect_right(starts, api.a)-1]
            need(api.inside(pop) and pop.key in pos, "unmatched API", run, device, api, pop)
            q = self.eq[pop.key]
            step = group[q.key]
            count[step][API[api.name]] += 1
            calls[step].append((pos[q.key], api.name))
            need(api.key not in nodes, "duplicate CANN connection", api)
            nodes[api.key] = (step, pos[q.key], api.name)
            if api.name in EVENT:
                want = "Enqueue@record_event" if EVENT[api.name] == "EVENT_RECORD" else "Enqueue@wait_event"
                need(q.name == want, "event queue mismatch", api, q)
                records[step].append((pos[q.key], api.name, api.key))
        for sid, seq in sorted(self.hw.items()):
            for _, key, name, kind, size, op in sorted(seq, key=lambda x:x[0]):
                if kind in PROFILE:
                    profile[kind] += 1
                    continue
                step, slot, src = nodes[key]
                if kind in EVENT.values():
                    need(EVENT.get(src) == kind and name == kind and key not in flows,
                         "bad event mapping", sid, key, src, kind)
                    flows[key].append(sid)
                    count[step][kind] += 1
                count[step]["physical"] += 1
                signature = (slot, src, name, kind, size, op)
                physical[step, sid].append(signature)
        need(set(profile) == PROFILE and sum(profile.values()) == len(PROFILE),
             "missing profile anchors", profile)
        signatures = []
        for step in STEPS:
            c = count[step]
            evt = [(slot, n, flows.get(key, [])) for slot,n,key in records[step]]
            need(c["record"] == c["EVENT_RECORD"] and c["wait"] >= c["EVENT_WAIT"], "event coverage", c)
            by_stream = []
            for sid in sorted(self.hw):
                seq = physical[step,sid]
                if seq:
                    by_stream.append((sid, len(seq), fingerprint(seq)))
            need(sum(item[1] for item in by_stream) == c["physical"], "physical coverage")
            row = dict(run=run, device=device, step=step, raw_queue=c["raw_queue"],
                destroy=c["destroy"], queue_no_destroy=len(slots[step]), non_event=c["non_event"],
                **{n:c[n] for n in API.values()}, physical=c["physical"],
                device_record=c["EVENT_RECORD"], device_wait=c["EVENT_WAIT"],
                wait_without_visible_task=c["wait"]-c["EVENT_WAIT"],
                queue_no_destroy_sha=fingerprint(slots[step]),
                submission_sha=fingerprint(calls[step]), event_sha=fingerprint(evt),
                hardware_by_queue_slot_sha=fingerprint(by_stream))
            out["steps"].append(row)
            signatures.append(tuple((k,v) for k,v in row.items() if k not in ("run","raw_queue","destroy")))
        return signatures
