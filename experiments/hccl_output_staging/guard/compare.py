"""Compare both rank reports: python3 guard/compare.py BASE_DIR CANDIDATE_DIR."""
import json
from pathlib import Path
import sys

from cases import cases, check


def load(path, rank, enabled):
    state = json.loads((path / f"rank{rank}.json").read_text())
    check(state["passed"] and state["output"] == enabled and state["rank"] == rank, (rank, path))
    raw = (path / f"rank{rank}.stderr").read_bytes()
    rows = state["cases"]
    check(len(rows) == len(cases()), path)
    for row, (name, size, eligible) in zip(rows, cases()):
        check(row["name"] == name and row["rank"] == rank and row["shard_bytes"] == size, row)
        check(row["immediate"] and row["full_check"] and row["async_checked"] == (name == "async"), row)
        begin, end = row["stderr_range"]
        hits = int(enabled and rank == 0 and eligible)
        check(raw[begin:end].count(b"NPU_OUTPUT_HIT") == hits == row["stage_output_hits"], row)
        check(raw[begin:end].count(b"NPU_STAGE_HIT") == row["stage_input_hits"], row)
    check(raw.count(b"NPU_OUTPUT_HIT") == sum(r["stage_output_hits"] for r in rows), path)
    return state


def main(base, candidate):
    for rank in (0, 1):
        a = load(base, rank, 0)
        b = load(candidate, rank, 1)
        for key in ("torch", "pta", "devices", "cpus"):
            check(a[key] == b[key], (rank, key, a[key], b[key]))
        for left, right in zip(a["cases"], b["cases"]):
            for key in ("name", "shard_bytes", "dtype", "shape", "out_offset", "out_mod512",
                        "src_mod512", "same_local_slot", "versions_before", "versions_after",
                        "delta", "grad_before", "grad_after", "stage_input_hits", "canaries"):
                check(left[key] == right[key], (rank, left["name"], key, left[key], right[key]))
            print(json.dumps(dict(rank=rank, case=left["name"], version_delta=left["delta"],
                                  input_hits=left["stage_input_hits"], output_hits=right["stage_output_hits"],
                                  base_peak_delta=left["peak_delta"], candidate_peak_delta=right["peak_delta"],
                                  candidate_live_delta=right["live_after_case"] - right["live_before_case"])))
    print("OUTPUT_GUARD_COMPARE_OK")


if __name__ == "__main__":
    check(len(sys.argv) == 3, "python3 guard/compare.py BASE_DIR CANDIDATE_DIR")
    main(*map(Path, sys.argv[1:]))
