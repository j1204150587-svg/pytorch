"""Check raw smoke logs and per-rank results, independent of step timing."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

BASE = ["aligned", "partial_alignment", "below_limit", "other_stream", "small",
        "async", "frozen_grad", "independent", "payload", "alltoall"]
EXTRA = ["alltoallv", "cross_stream_wait", "shared_storage", "output_offset", "grad_enabled"]
HIT = re.compile(r"NPU_STAGE_HIT device=(\d+) bytes=(\d+) mod512=(\d+) free=(\d+) slot=(-?\d+)")


def expected(extra):
    counts = Counter()
    for rank in (0, 1):
        if extra:
            for i in (1, 2):
                counts[rank, 2*(2**28 + 512*i + rank*256), 336, -1] += 1
        else:
            counts[rank, 2*(2**28 + 168), 336, rank] += 1 + 2*rank
            counts[rank, 2**29, 336, -1] += 1
    if not extra:
        counts[1, 3009491280, 336, 1] += 7
    return counts


def verify_rows(rows, rank, extra):
    assert [r["case"] for r in rows] == (EXTRA if extra else BASE)
    assert all(r["rank"] == rank for r in rows)
    if not extra:
        assert len(rows[-2]["ns"]) == 7 and rows[-2]["sz"] == 1504745640
        return
    for i, r in enumerate(rows, 1):
        q = 2**26
        matrix = [[q, 3*q + i*512], [2*q, 2*q + i*512 + 256]]
        assert r["send"] == matrix[rank] and r["recv"] == [row[rank] for row in matrix]
        assert r["sz"] == sum(r["send"]) and r["mod"] == 336
        assert r["outmod"] == (256 if r["case"] == "output_offset" else 0)
        assert r["same_storage"] == (r["case"] == "shared_storage")
        assert r["aux_wait"] == (r["case"] == "cross_stream_wait")


def check(root, name, enabled, extra, elf):
    log = (root / f"{name}.log").read_text(encoding="utf8", errors="replace")
    assert (root / f"{name}.exit").read_text().strip() == "0"
    loaded = [line.split()[-1] for line in log.splitlines() if line.startswith("loaded ")]
    assert loaded == [elf, elf], (name, loaded)
    hits = HIT.findall(log)
    assert len(hits) == log.count("NPU_STAGE_HIT")
    assert all(int(h[3]) >= 512 << 20 for h in hits)
    observed = Counter((int(r), int(b), int(m), int(s)) for r, b, m, free, s in hits)
    target = expected(extra) if enabled else Counter()
    assert observed == target, (name, "extra", observed - target, "missing", target - observed)
    for rank in (0, 1):
        path = root / name / f"smoke{rank}.jsonl"
        verify_rows([json.loads(x) for x in path.read_text().splitlines()], rank, extra)
    print(f"{name} verified {len(hits)} hits, {len(EXTRA if extra else BASE)} cases per rank")


def main():
    if sys.flags.optimize or len(sys.argv) > 2:
        raise SystemExit("use python3 -B check_hard.py [directory]")
    root = Path(sys.argv[1] if len(sys.argv) == 2 else ".")
    import os
    elf = os.environ["EXPECTED_ELF"]
    assert re.fullmatch(r"[0-9a-f]{64}", elf)
    for prefix, extra in [("gm", False), ("gx", True)]:
        for enabled in (0, 1):
            check(root, f"{prefix}{enabled}", enabled, extra, elf)


if __name__ == "__main__":
    main()
