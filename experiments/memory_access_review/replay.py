"""Offline GM traffic sensitivity. Reads only the historical schedule archive."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tarfile


HERE = Path(__file__).resolve().parent
SCHEDULE = 'Qwen3-MoE-Infra67-schedule'
CHECKSUMS = '958590e65806f7df9eb4631d06170efdd01cfa58d17867cb1dc8d0fc79400cc9'
SHAPES = 'aab36fc5957b2aa3ed195b23fa2a8648b74921c12380abd96fb4cd4c58f95ae8'
ELF = 'cc3bf1add132ec7a8fdf8a8950ebed29820d29e04abcad2621ee1b6c97f1fe64'
PROFILES = ('da', 'dd', 'dmem', 'ddmem', 'dcache', 'ddcache')
MEM = ('dmem', 'ddmem')
CORES, MHZ = 20, 1650
MIB = 1 << 20
CI = 'aic_GM_to_L1_datas(KB)'
VI = 'aiv_GM_to_UB_datas(KB)'
MATRICES = {'MatMulV2', 'MatMulV3', 'BatchMatMulV2', 'BatchMatMulV3', 'GroupedMatmul'}


def require(cond, where):
    if not cond:
        raise ValueError(where)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def index(raw):
    return {k: h for h, k in (s.split(None, 1) for s in raw.decode().splitlines())}


def manifest(entries):
    return ''.join(f'{h}  {k}\n' for k, h in sorted(entries.items())).encode()


def table(records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=records[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode()


def checked(root):
    source = root / SCHEDULE
    base = source / 'evidence'
    need = {}

    def read(path, expected, data=None):
        if data is None:
            data = path.read_bytes()
        require(sha(data) == expected, path)
        need[path.relative_to(root).as_posix()] = expected
        return data

    files = index(read(base / 'checksums.sha256', CHECKSUMS))

    def evidence(path):
        return read(base / path, files[path])

    old = json.loads(read(source / 'limits' / 'current.json', SHAPES))
    for rank in ('rank000', 'rank001'):
        require(old['checked_shapes'][rank]['padded_lengths_60'] == {'32': 60}, rank)
    for f in ('qwen_ranker.py', 'experts.py', 'synthetic_data.py', 'train.py'):
        evidence('workload/' + f)
    for f in ('meter/sitecustomize.py', 'overlay/sitecustomize.py', 'variant-bound.sh'):
        evidence(f)
    for d, first, metric in [('dmem', 'memory', 'MemoryAccess'), ('dcache', 'cache', 'L2Cache')]:
        src = evidence('variant-' + d + '.sh').decode()
        require(src.startswith('source variant-bound.sh\nsource variant-' + first + '.sh'), d)
        require('PYTHONPATH="$PWD/meter:$PYTHONPATH"' in evidence('variant-' + first + '.sh').decode(), d)
        log = evidence('d' + d + '.log').decode(errors='replace')
        require(log.count('Q67_AIC ' + metric + ' ') == 2 and 'CHECKPOINT_SIDE 1 AUDIT 0' in log, d)
    fields = dict(s.split('=', 1) for s in evidence('refs/device_spec.txt').decode().splitlines() if '=' in s)
    require(fields['SoC_version'] == 'Ascend910_9362' and int(fields['cube_core_cnt']) == CORES
            and fields['l2_read_rate'] == '110', 'platform')
    for chip in (0, 1):
        require(f'3 {chip} max 9 0 {MHZ}' in evidence('refs/max_clock.txt').decode(), 'DCMI')
    blocks = json.loads(evidence('adpxj.json'))
    steady = [next(s for s in blocks[f'steady{i}']['names'] if s.endswith('a')) for i in range(1, 5)]
    require(steady == list(old['baseline_ms']), 'A names')
    calls = {}
    timings = []
    for run in steady + list(PROFILES):
        diag = run in PROFILES
        n, warm = (3, 3) if diag else (50, 10)
        log = evidence(run + '.log').decode(errors='replace')
        if not diag:
            require('variant base 00000 mode steady' in log, run)
        times = []
        for rank in (0, 1):
            folder = f'{run}/rank00{rank}/'
            rt, ds, met = [json.loads(evidence(folder + f + '.json')) for f in ('runtime', 'deepspeed', 'metrics')]
            require(rt['rank'] == rank and rt['world_size'] == 2 and rt['encoder_layers'] == 28
                    and rt['num_experts'] == 32 and rt['top_k'] == 5 and rt['checkpoint_layers']
                    and rt['torch'] == '2.10.0+cpu' and rt['seed'] == 1234 and rt['batch_size_per_rank'] == 1024
                    and rt['warmup_steps'] == warm and rt['profiled'] == diag
                    and list(rt['libtorch_npu'].values()) == [ELF], folder)
            require(ds['bf16']['enabled'] and ds['zero_optimization']['stage'] == 1
                    and not ds['zero_optimization']['overlap_comm'], folder)
            require(met['steps'] == n and met['global_steps'] == n + warm and not met['skipped_steps']
                    and met['profiled'] == diag and len(met['step_shapes']) == n
                    and all(x['samples'] == 1024 for x in met['step_shapes']), folder)
            key = (rank, diag)
            require(calls.setdefault(key, met['step_shapes']) == met['step_shapes'], folder)
            if not diag:
                times.append(met['synchronized_seconds'])
        if not diag:
            ms = max(times) * 1000 / n
            require(abs(ms - old['baseline_ms'][run]) < 1e-8, run)
            timings.append(dict(leg=run, rank0_seconds=times[0], rank1_seconds=times[1], ms=ms))
    capacity = statistics.median(t['ms'] for t in timings)
    return need, read, index(evidence('trace.sha256')), timings, capacity


def payload(row, kind):
    raw = row[kind]
    x = Decimal(0 if raw in ('N/A', '') else raw) * 1024
    require(x >= 0 and x == int(x), raw)
    return int(x)


def shape(text):
    return tuple(map(int, text.strip('"').split(',')))


def classify(row):
    # Exclude the router, head, and all non-matrix kernels.
    op = row['Type']
    if op not in MATRICES:
        return None
    a, b = map(shape, row['Input Shapes'].strip('"').split(';')[:2])
    c = shape(row['Output Shapes'])
    if op == 'GroupedMatmul':
        require(a[0] == 163840, a)
        if len(b) == 2:
            require(b[0] == a[0] and c == (32, a[1], b[1]), (a, b, c))
            macs = a[0] * a[1] * b[1]
        else:
            require(c[0] == a[0] and b[0] == 32 and sorted(b[1:]) == sorted((a[1], c[1])), (a, b, c))
            macs = a[0] * a[1] * c[1]
        return 'gmm', macs, macs * 3 // 128
    if a[:2] == (1024, 16):
        require(b[:2] == c[:2] == a[:2] and len(a) == len(b) == len(c) == 4, (a, b, c))
        require(math.prod(a[2:] + b[2:] + c[2:]) == (32 * 32 * 128)**2, (a, b, c))
        return 'attn', math.prod(a[:2]) * 32 * 32 * 128, 2 * (math.prod(a) + math.prod(b))
    if len(a) == len(b) == len(c) == 2 and 32768 in a and 32 not in a + b + c:
        z = math.prod(a + b + c)
        macs = math.isqrt(z)
        require(macs ** 2 == z and macs in (2**35, 2**36), (a, b, c))
        if 32768 in b:
            return 'qkvo_dw', macs, macs * 3 // 512
        return 'qkvo', macs, macs * 3 // 128
    return None


# Position relative to the first GMM of each original forward layer.
# Charge only the large inputs, and only the 1024 columns read by each Slice.
NORM = [(0, 'Cast', 64), (1, 'Pows', 128), (2, 'ReduceMean', 128),
        (5, 'Mul', 128), (6, 'Cast', 128), (7, 'Mul', 64)]
CUTS = {
    'pre_qkv': [(i - 87, kind, size) for i, kind, size in NORM],
    'pre_o': [(-34, 'Transpose', 128)],
    'post_o': [(-32, 'Add', 128)] + [(i - 31, kind, size) for i, kind, size in NORM],
    'gate': [(1, 'Slice', 320), (2, 'Swish', 320), (3, 'Slice', 320), (4, 'Mul', 640)],
    'reduction': [(8, 'GatherV3', 320), (9, 'Mul', 320), (10, 'ReduceSum', 320), (11, 'Add', 128)],
}
ANCHORS = {-79:'MatMulV3', -70:'MatMulV3', -61:'MatMulV3', -41:'BatchMatMulV2', -35:'BatchMatMulV2',
           -33:'MatMulV3', -23:'MatMulV2', 0:'GroupedMatmul', 5:'GroupedMatmul'}


def validate_step(rows, run, card, step, details):
    meta = dict(run=run, card=card, step=step)
    require(len(rows) == (12603 if step == 4 else 12602), (meta, len(rows)))
    starts = [i for i, r in enumerate(rows) if r['Type'] == 'GroupedMatmul']
    streams = Counter(rows[i]['Stream ID'] for i in starts)
    require(streams == ({'43': 56, '47': 168} if run == 'dd' else {'47': 224}), (meta, streams))
    tags = dict(meta, kernels=len(rows), gmm_streams=' '.join(f'{k}={v}' for k, v in sorted(streams.items())))
    if run not in MEM:
        return tags
    gmm = starts[:56:2]
    require(len(gmm) == 28 and all(b - a == 99 for a, b in zip(gmm, gmm[1:])), meta)
    total, peak = 0, 0
    by = defaultdict(list)
    for i, row in enumerate(rows):
        size = payload(row, CI)
        if size:
            require(row['Type'] in MATRICES and row['Input Data Types'].startswith('DT_BF16;DT_BF16'), meta)
            total += size
            peak = max(peak, size / (CORES * MHZ * float(row['Duration(us)'])))
        group = classify(row)
        if group is not None:
            role, mac, charge = group
            require(size >= charge and row['Output Data Types'] == 'DT_BF16', (meta, role, charge, size))
            by[role].append((size, charge, mac))
    require(sum(payload(r, CI) > 0 for r in rows) == 1051, meta)
    sizes = dict(gmm=224, qkvo=336, qkvo_dw=112, attn=224)
    require({k:len(v) for k,v in by.items()} == sizes, meta)
    require(sum(row[2] for row in by['gmm']) == 28 * 4 * 163840 * 3 * 1024**2, meta)
    require(sum(row[2] for k in ('qkvo', 'qkvo_dw') for row in by[k]) == 28 * 4 * 32768 * 6 * 1024**2, meta)
    require(sum(row[2] for row in by['qkvo']) == 28 * 3 * 32768 * 6 * 1024**2, meta)
    cube = sum(x[1] for v in by.values() for x in v)
    subset = sum(x[1] for k in ('gmm', 'qkvo') for x in by[k])
    selected = set()
    for start in gmm:
        for j, kind in ANCHORS.items():
            require(rows[start+j]['Type'] == kind, (meta, j, kind))
        for role, items in CUTS.items():
            for j, kind, mib in items:
                row = rows[start+j]
                require(start+j not in selected, (start, j))
                selected.add(start+j)
                size = payload(row, VI)
                require(row['Type'] == kind and size >= mib * MIB and not payload(row, CI) and row['Stream ID']=='47',
                        (meta, j, start, row['Type'], kind, size, mib * MIB))
                by[role].append((size, mib * MIB, 0))
    require(len(selected) == 616, meta)
    end = 0
    for i, row in enumerate(rows):
        if i in selected or classify(row) is not None:
            t = Decimal(row['Start Time(us)'])
            require(t >= end and row['Stream ID'] == '47', (meta, i, t, end))
            end = t + Decimal(row['Duration(us)'])
    for role, group in sorted(by.items()):
        details.append(dict(meta, role=role, path='GM_L1' if role in sizes else 'GM_UB', kernels=len(group),
                            macs=sum(x[2] for x in group), measured_bytes=sum(x[0] for x in group),
                            scenario_bytes=sum(x[1] for x in group), min_surplus_bytes=min(x[0]-x[1] for x in group)))
    vec = sum(x[1] for k in CUTS for x in by[k])
    tags.update(aic_all_bytes=total, aic_measured_max_B_per_core_cycle=peak,
                aic_subset_bytes=subset, aic_scenario_bytes=cube, aiv_cut_scenario_bytes=vec)
    return tags


def aggregate(root):
    need, read, traces, timings, baseline = checked(root)
    todo = {(run, rank) for run in PROFILES for rank in ('rank000', 'rank001')}
    steps, details = [], []
    archive = root / (SCHEDULE + '-traces.tgz')
    with tarfile.open(archive, 'r|gz', bufsize=2**20) as tf:
        for item in tf:
            path = item.name.split('/')
            if path[-1] != 'kernel_details.csv' or len(path) < 3 or (path[0], path[1]) not in todo:
                continue
            run, rank = path[:2]
            todo.remove((run, rank))
            raw = read(archive / item.name, traces[item.name], tf.extractfile(item).read())
            group = defaultdict(list)
            for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
                if r['Name'].startswith('hcom_'):
                    continue
                require(int(r['Device_id']) == int(rank[-1])+6, item.name)
                group[int(r['Step Id'])+1].append(r)
            require(sorted(group) == [4,5,6], item.name)
            for j in sorted(group):
                steps.append(validate_step(group[j], run, int(rank[-1])+6, j, details))
            del group, raw
            if not todo:
                break
    require(not todo, todo)
    order = lambda r: (r['run'], r['card'], r['step'])
    steps.sort(key=order)
    details.sort(key=order)
    mem = [r for r in steps if r['run'] in MEM]
    require(len(mem) == 12 and len(steps) == 36, 'card steps')
    [aic] = {r['aic_scenario_bytes'] for r in mem}
    [subset] = {r['aic_subset_bytes'] for r in mem}
    [aiv] = {r['aiv_cut_scenario_bytes'] for r in mem}
    target = baseline / 10
    models = []
    for vc in (0, 8.448, 4.224):  # per-chip TB/s. 0 excludes these AIV windows.
        vec_ms = aiv / vc / 1e9 if vc else 0
        required_rate = aic / ((target - vec_ms) * CORES * MHZ * 1000)
        for rate in (110, 128, 136, 144, 160):
            core_ms = aic / (rate * CORES * MHZ * 1000)
            wall = core_ms + vec_ms
            models.append(dict(aic_B_per_core_cycle=rate, aiv_TB_s=vc or 'omit',
                               aic_ms=core_ms, aiv_ms=vec_ms, floor_ms=wall,
                               conditional_cap=baseline/wall, necessary_aic_B_per_core_cycle=required_rate))
    span = [r['aic_all_bytes'] for r in mem]
    result = dict(baseline_ms=baseline, budget_ms=target, measured_aic_12_steps_bytes=[min(span),max(span)],
                  max_aic_kernel_B_per_core_cycle=max(r['aic_measured_max_B_per_core_cycle'] for r in mem),
                  if_observed_min_bytes_required_B_per_core_cycle=min(span)/(target*CORES*MHZ*1000),
                  subset_bytes=subset, subset_required_B_per_core_cycle=subset/(target*CORES*MHZ*1000),
                  subset_ms_at_128=subset/(128*CORES*MHZ*1000), subset_cap_at_128=baseline*(128*CORES*MHZ*1000)/subset,
                  aic_scenario_bytes=aic, aiv_scenario_bytes=aiv,
                  required_aic_TB_s_if_aiv_omitted=aic/target/1e9)
    outputs = {'inputs.sha256':manifest(need), 'legs.csv':table(timings),
               'streams.csv':table([{k:r[k] for k in ('run','card','step','kernels','gmm_streams')} for r in steps]),
               'payloads.csv':table(mem), 'roles.csv':table(details), 'rates.csv':table(models),
               'summary.json':(json.dumps(result, indent=2, allow_nan=False)+'\n').encode()}
    outputs['results.sha256'] = manifest({k:sha(v) for k,v in outputs.items()})
    return outputs


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=HERE.parent, help='Parent of the schedule data and traces')
    p.add_argument('--check', action='store_true', help='Recompute in memory and compare every output')
    arg = p.parse_args()
    data = aggregate(arg.root.resolve())
    for name, raw in data.items():
        if arg.check:
            require((HERE / name).read_bytes() == raw, name)
        else:
            (HERE / name).write_bytes(raw)
    print(data['summary.json'].decode(), end='')
    print('Verified' if arg.check else 'Written', len(data), 'files')
