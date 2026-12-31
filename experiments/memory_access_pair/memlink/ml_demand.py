"""Check the optional traffic scenario. Shortfalls are reported, never silently dropped."""
import math
from collections import Counter
from ml_front import expect

MATS = {"MatMulV2","MatMulV3","BatchMatMulV2","BatchMatMulV3","GroupedMatmul"}


def shape(text):
    return tuple(map(int, text.strip('"').split(',')))


def classify(row):
    # Exclude the router, head, and all non-matrix kernels.
    op = row['Type']
    if op not in MATS:
        return None
    a, b = map(shape, row['Input Shapes'].strip('"').split(';')[:2])
    c = shape(row['Output Shapes'])
    if op == 'GroupedMatmul':
        expect(a[0] == 163840, a)
        if len(b) == 2:
            expect(b[0] == a[0] and c == (32, a[1], b[1]), (a, b, c))
            macs = a[0] * a[1] * b[1]
        else:
            expect(c[0] == a[0] and b[0] == 32 and sorted(b[1:]) == sorted((a[1], c[1])), (a, b, c))
            macs = a[0] * a[1] * c[1]
        return 'gmm', macs, macs * 3 // 128
    if a[:2] == (1024, 16):
        expect(b[:2] == c[:2] == a[:2] and len(a) == len(b) == len(c) == 4, (a, b, c))
        expect(math.prod(a[2:] + b[2:] + c[2:]) == (32 * 32 * 128)**2, (a, b, c))
        return 'attn', math.prod(a[:2]) * 32 * 32 * 128, 2 * (math.prod(a) + math.prod(b))
    if len(a) == len(b) == len(c) == 2 and 32768 in a and 32 not in a + b + c:
        z = math.prod(a + b + c)
        macs = math.isqrt(z)
        expect(macs ** 2 == z and macs in (2**35, 2**36), (a, b, c))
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


def windows(rows, arm):
    main = [r for r in rows if r["Stream ID"] == "47"]
    first = [i for i,r in enumerate(main) if r["Type"] == "GroupedMatmul"][:56:2]
    private = arm == "p"
    expect(len(first) == 28 and all(b-a == 99-2*private for a,b in zip(first,first[1:])), "forward GMM spacing")
    positions = set()
    for pivot in first:
        expect(pivot >= 87 and all(main[pivot+i]["Type"] == tag for i,tag in ANCHORS.items()), "attention anchors")
        for role,items in CUTS.items():
            for offset,kind,mb in items:
                idx = pivot + offset - 2*int(private and role == "reduction")
                r = main[idx]
                expect(idx not in positions and r["Type"] == kind, "AIV anchor", role, offset, idx, kind)
                positions.add(idx)
                yield r, role, mb * 2**20
    expect(len(positions) == 616,"AIV cut count")


def scenario(rows,arm,traffic):
    row_counts = Counter()
    amounts = Counter()
    def add(role,tag,observed,assumed):
        row_counts[role] += 1
        amounts[tag+"_scenario_bytes"] += assumed
        amounts[tag+"_selected_bytes"] += observed
        amounts[tag+"_below_count"] += int(observed < assumed)
        amounts[tag+"_below_bytes"] += max(0,assumed-observed)

    for row in rows:
        shape_group = classify(row)
        if shape_group is not None:
            role, _, assumed = shape_group
            add(role, "aic", traffic(row,"aic_GM_to_L1"),assumed)
    expect(row_counts == {"gmm":224,"qkvo":336,"qkvo_dw":112,"attn":224}, "matrix group",row_counts)
    for row,role,assumed in windows(rows,arm):
        add(role,"aiv",traffic(row,"aiv_GM_to_UB"),assumed)
    expect(amounts["aic_scenario_bytes"] == 1838648655872 and amounts["aiv_scenario_bytes"] == 124017180672,
           "changed scenario")
    return dict(amounts)
