"""Read the paired export without extracting it. All clocks are integer ns."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from typing import NamedTuple

FILES = ("trace_view.json", "kernel_details.csv", "step_trace_time.csv")
def runs_for(pair):
    require(pair in ("bf","pj","bj","bp"), "unsupported pair", pair)
    a,b = pair
    return "d"+a,"d"+b,"d2"+b,"d2"+a


def pairs_for(pair):
    a,b,rb,ra = runs_for(pair)
    name = pair.upper()
    return [(a,b,name),(ra,rb,name[::-1])]


def repeat_for(pair):
    a,b,rb,ra = runs_for(pair)
    return [(a,ra,pair[0].upper()*2),(b,rb,pair[1].upper()*2)]



STEPS = (4, 5, 6)
DEVICES = (6, 7)
MAIN = 47
# Same signature as demand/validation/level2.py, with Mix Block Num checked separately.
FIELDS = ("Name", "Type", "Accelerator Core", "Block Num", "Input Shapes", "Input Data Types",
          "Input Formats", "Output Shapes", "Output Data Types", "Output Formats")
LAUNCH = ("AscendCL@aclrtLaunchKernelWithHostArgs", "Runtime@KernelLaunchWithHandle",
          "AscendCL@aclrtMemcpyAsync")
RECORD, WAIT = "AscendCL@aclrtRecordEvent", "AscendCL@aclrtStreamWaitEvent"
OTHER = ("Node@launch", "AscendCL@aclnnInplaceCopy", "AscendCL@aclrtReduceAsync",
         "AscendCL@aclrtRecordNotify", "AscendCL@aclrtWaitAndResetNotify")
API = (*LAUNCH, *OTHER, RECORD, WAIT)
PROFILE = ("PROFILING_ENABLE", "PROFILING_DISABLE", "PLACE_HOLDER_SQE")
EVENT = {"EVENT_RECORD":(RECORD, "Enqueue@record_event"), "EVENT_WAIT":(WAIT, "Enqueue@wait_event")}
SOURCES = {
    "traces.sha256":"1c8107d09996d635f12fd8ccde6cd68ff4dc99f9f9440b9db43b2b6b5de5e7e4",
    "results.sha256":"3e824bd4d725f5db0a95bda166b76ebb3ab13ddfa24fc90df8049f0db198d4b3",
    "archive":"dc71b6b88a35e653d45d1b2f2b767ddb565a5156f836d0186d9b3f34f9c4bda0",
}


def require(condition, *why):
    if not condition:
        raise ValueError(*why)


def one(records, *why):
    rows = list(records)
    require(len(rows) == 1, "expected exactly one", *why, len(rows), rows[:2])
    return rows[0]


def sha(raw):
    return sha256(raw).hexdigest()


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha(packed(value).encode())


def ns(value):
    return round(Decimal(str(value))*1000)


def csvrows(blob):
    return csv.DictReader(io.TextIOWrapper(io.BytesIO(blob), encoding="utf-8-sig"))


def verified(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected.lower(), "SHA-256 mismatch", path.name, sha(raw))
    return raw


def manifest(path, expected):
    hashes = {}
    for line in verified(path, expected).decode("utf-8-sig").splitlines():
        checksum, name = line.split("  ", 1)
        name = name.removeprefix("./")
        require(name not in hashes and len(checksum) == 64, "bad manifest", name)
        hashes[name] = checksum.lower()
    return hashes


def sources(args, out):
    fixture = args.self_test
    runs = runs_for(args.pair)
    archive = args.history/"preview.tgz" if fixture else args.archive
    manifest_path = args.history/"refs/traces.sha256" if fixture else args.manifest
    lock = SOURCES["traces.sha256"] if fixture else args.manifest_sha256.lower()
    hashes = manifest(manifest_path, lock)
    refs = None
    if fixture:
        base = args.history/"l2/replay"
        r = manifest(base/"results.sha256", SOURCES["results.sha256"])
        refs = {name:list(csvrows(verified(base/(name+".csv"),r[name+".csv"])))
                for name in ("steps","submitted","intervals","counts")}
    entries = {}
    others = {}
    wanted = {(r, k, f) for r in runs for k in ("rank000","rank001") for f in FILES}
    for name,h in hashes.items():
        p = name.split("/")
        require(len(p)>=3 and p[-1] in FILES and p[1] in ("rank000","rank001")
                and p[0] in {"d"+i+j for i in ("","2") for j in "bpfj"},"unknown file",name)
        if p[0] not in runs:
            others[name]=h
            continue
        key = (p[0],p[1],p[-1])
        require(key in wanted, "unknown or duplicate input", name)
        wanted.remove(key)
        entries[name] = (h,key)
    require(not wanted, "missing manifest entries", sorted(wanted))
    h = sha256()
    with archive.open("rb") as fp:
        for buf in iter(lambda: fp.read(1<<20), b""):
            h.update(buf)
    expected = SOURCES["archive"] if fixture else args.archive_sha256
    require(not expected or h.hexdigest() == expected.lower(), "archive digest", h.hexdigest())
    out["sources"].append(dict(archive=archive.name, archive_sha256=h.hexdigest(),
        manifest=manifest_path.name, manifest_sha256=lock, selected=len(entries),extra_verified=len(others),
        results_sha256=SOURCES["results.sha256"] if fixture else ""))

    def read(name, raw):
        expected, (run,rank,kind) = entries.pop(name)
        d = 6+int(rank[-1])
        require(sha(raw) == expected, "input digest", name, sha(raw))
        out["inputs"].append(dict(run=run,device=d,file=name,sha256=expected,bytes=len(raw)))
        pending[run,d][kind] = raw
        if len(pending[run,d]) == 3:
            return run,d,pending.pop((run,d)),refs

    pending = defaultdict(dict)
    with tarfile.open(archive, "r|gz") as archive_file:
        for member in archive_file:
            name = member.name.removeprefix("./")
            if name in others:
                require(member.isfile() and sha(archive_file.extractfile(member).read())==others.pop(name),
                        "extra input digest",name)
                continue
            require(member.isfile() and name in entries, "unexpected archive member", name)
            pair = read(name,archive_file.extractfile(member).read())
            if pair is not None:
                yield pair
                del pair
    require(not entries and not pending and not others, "missing archive input", sorted(entries))


class Span(NamedTuple):
    a: int
    b: int
    sid: int
    n: str
    key: int
    task: int

    @property
    def dt(self):
        return self.b-self.a

    def inside(self, outer):
        return self.sid == outer.sid and outer.a <= self.a <= self.b <= outer.b+1


def intersection(x,y):
    return max(0, min(x.b,y.b)-max(x.a,y.a))


def union(spans, lo=0, hi=10**24):
    total, last = 0, lo
    for x in sorted(spans):
        if x.a >= hi:
            break
        total += max(0, min(x.b,hi)-max(last,x.a))
        last = max(last,x.b)
    return total


class Ordered:
    def __init__(self, spans):
        self.items = sorted(spans, key=lambda x:x.a)
        self.starts = [x.a for x in self.items]

    def cover(self, lo, hi):
        i = max(0,bisect_right(self.starts,lo)-1)
        return union(self.items[i:bisect_left(self.starts,hi)],lo,hi)


class Trace:
    def __init__(self, blob):
        data = json.loads(blob)
        if isinstance(data,dict):
            data = data["traceEvents"]
        pid = {x["pid"]:x["args"]["name"] for x in data if x.get("name") == "process_name"}
        buckets = defaultdict(list)
        self.hw, self.comm, self.ctask, self.api = {}, {}, {}, {}
        for x in data:
            if x.get("ph") != "X":
                continue
            n, args, cat = x["name"], x.get("args") or {}, x.get("cat")
            proc = pid[x["pid"]]
            if proc == "Ascend Hardware":
                group = "hw"
            elif proc == "Communication" and n.startswith("hcom_"):
                group = "comm"
            elif proc == "Communication" and "stream id" in args:
                group = "ctask"
            elif proc == "CANN" and n in API:
                group = "api"
            elif cat in ("enqueue","dequeue"):
                group = cat
            elif proc == "Overlap Analysis" and n == "Free":
                group = "free"
            elif n.startswith("ProfilerStep#"):
                group = "cpu"
            elif n in ("jagged_input_and_h2d","ranking_forward_and_loss","c10d::_allgather_base_"):
                group = n
            elif cat == "cpu_op" and n in ("Event::wait","Event::record"):
                group = "cpu_event"
            elif cat == "cpu_op" and n.startswith("aten::"):
                group = "aten"
            else:
                continue
            a = ns(x["ts"])
            s = Span(a,a+ns(x["dur"]), int(args.get("stream id",x["tid"])), n,
                     int(args.get("correlation_id",args.get("connection_id",-1))),
                     int(args.get("Task Id",args.get("task id",-1))))
            buckets[group].append(s)
            if group == "hw":
                require(s.sid == args.get("Physic Stream Id", s.sid), "wrong physical lane", s)
                self.hw[s] = (n,args["Task Type"],args.get("size(B)"),args.get("operation"))
            elif group == "api":
                require(s.key not in self.api, "duplicate CANN connection", s)
                self.api[s.key] = s
            elif group == "comm":
                self.comm[s] = (n.split("__")[0],args["data_type"],args["count"],args["rank_size"],
                                args["alg_type"],args.get("relay"),args.get("retry"))
            elif group == "ctask":
                self.ctask[s] = (s.sid,n,args["size(Byte)"],args["src rank"],args["dst rank"],
                                  args["link type"],args["transport type"])
        del data
        for rows in buckets.values():
            rows.sort(key=lambda x:x.a)
        for group,lookup in (("hw",self.hw), ("comm",self.comm), ("ctask",self.ctask)):
            require(len(lookup) == len(buckets[group]), "duplicate records", group)
        self.b = buckets
        self.free = Ordered(buckets["free"])
        require(all(x.b <= y.a+1 for x,y in zip(self.free.items,self.free.items[1:])), "overlapping Free")
        self.cpu = buckets["cpu"]
        require([int(x.n[13:])+1 for x in self.cpu] == list(STEPS), "ProfilerStep mismatch", self.cpu)
        self.queue = sorted(buckets["enqueue"], key=lambda s:s.key)
        self.eq = {x.key:x for x in self.queue}
        self.pops = {x.key:x for x in buckets["dequeue"]}
        require(len(self.queue) == len(self.eq) == len(self.pops) == len(buckets["dequeue"]) and
                self.eq.keys() == self.pops.keys() and len({x.sid for x in self.pops.values()}) == 1,
                "missing, duplicate or unpaired queue record")
        require(all(q.n.replace("Enqueue@","Dequeue@") == self.pops[q.key].n for q in self.queue),
                "queue service name mismatch")
        self.source, self.ordinal = {}, {}
        self.non_event = []
        for q in self.queue:
            step = one((i for i,s in zip(STEPS,self.cpu) if s.a <= q.a < s.b), "queue step",q)
            self.source[q.key] = step
            self.ordinal[q.key] = len(self.non_event)
            if not q.n.endswith("_event"):
                self.non_event.append(q)
        starts = [x.a for x in buckets["dequeue"]]
        self.parents = {}
        for api in self.api.values():
            pop = buckets["dequeue"][bisect_right(starts,api.a)-1]
            require(api.inside(pop), "CANN call outside its queue service", api,pop)
            self.parents[api.key] = pop.key
        # Match explicit PyTorch events using their CPU scopes. Allocator-generated
        # device records lack these scopes and must never satisfy a functional edge.
        self.functional = {}
        by_tid = defaultdict(list)
        for s in buckets["cpu_event"]:
            by_tid[s.sid].append(s)
        starts = {tid:[s.a for s in rows] for tid,rows in by_tid.items()}
        for q in self.queue:
            if q.n not in ("Enqueue@record_event","Enqueue@wait_event"):
                continue
            index = bisect_right(starts.get(q.sid,()), q.a)-1
            if index >= 0:
                s = by_tid[q.sid][index]
                if q.inside(s):
                    require(q.n == "Enqueue@"+s.n[7:]+"_event", "event CPU scope", q,s)
                    self.functional[q.key] = s
        self.protections = defaultdict(list)
        for s in buckets["aten"]:
            if s.n=="aten::record_stream":
                self.protections[s.sid].append(s)
        self.by_q, self.by_step = defaultdict(list), defaultdict(list)
        self.events = []
        for x in buckets["hw"]:
            if self.hw[x][1] in PROFILE:
                continue
            q,p,a = self.link(x)
            self.by_q[q.key].append(x)
            self.by_step[self.source[q.key]].append(x)
            if x.n in EVENT:
                require(EVENT[x.n] == (a.n,q.n), "event linkage", x,a,q)
                self.events.append(x)
        self.events.sort(key=self.order)
        self.event_keys = [self.parents[x.key] for x in self.events]

    def link(self, x):
        cid = self.parents[x.key]
        return self.eq[cid],self.pops[cid],self.api[x.key]

    def order(self,x):
        return self.parents[x.key],self.api[x.key].a,x.a

    def between(self, before, after):
        a,b = self.parents[before.key],self.parents[after.key]
        return self.events[bisect_right(self.event_keys,a):bisect_left(self.event_keys,b)]

    def kernels(self,raw,d):
        idx = {(x.a,x.sid,x.task):x for x,h in self.hw.items()
               if h[1].startswith(("AI_", "MIX_", "KERNEL"))}
        groups = defaultdict(dict)
        self.mix, self.csv = {}, {}
        for r in csvrows(raw):
            if r["Name"].startswith("hcom_"):
                continue
            key = ns(r["Start Time(us)"]),int(r["Stream ID"]),int(r["Task ID"])
            x = idx.pop(key)
            require(int(r["Device_id"]) == d and x.n == r["Name"] and
                    abs(ns(r["Duration(us)"])-x.dt) <= 1, "kernel CSV vs hardware",d,key,x)
            groups[int(r["Step Id"])+1][x] = tuple(r[k] for k in FIELDS)
            self.mix[x] = r["Mix Block Num"]
            self.csv[x] = x._replace(b=x.a+ns(r["Duration(us)"]))
        require(not idx and sorted(groups) == list(STEPS), "missing kernel rows",list(idx)[:2])
        return groups
