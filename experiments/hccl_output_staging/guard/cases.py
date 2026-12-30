"""Independent two-rank tests of synchronous HCCL output staging."""
GIB = 1 << 30


def cases():
    # name, bytes per rank, eligible on the aligned local slot
    return [
        ("aligned336", GIB + 336, True),
        ("aligned80", GIB + 80, True),
        ("no_grad", GIB + 336, True),
        ("below_limit", GIB // 2 + 336, False),
        ("other_residue", GIB + 112, False),
        ("fp16", GIB + 336, False),
        ("separate_input", GIB + 336, False),
        ("same_storage_other_range", GIB + 336, False),
        ("aligned_offset", GIB + 336, False),
        ("unaligned_offset", GIB + 336, False),
        ("matrix", GIB + 336, False),
        ("grad_input", GIB + 336, False),
        ("inference", GIB + 336, False),
        ("other_stream", GIB + 336, False),
        ("async", GIB + 336, False),
        ("recycle0", GIB + 336, True),
        ("recycle1", GIB + 336, True),
        ("recycle2", GIB + 336, True),
    ]


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)
