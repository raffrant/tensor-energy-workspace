"""Re-integrate sampled GPU traces and compare paired measurement methods."""
import argparse
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median


def check_trace(row):
    end = row["duration_s"]
    samples = [(t, w) for t, w, *_ in row["trace"] if 0 <= t <= end and 0 < w < math.inf]
    if len(samples) != row["sample_count"] or len(samples) < 10:
        raise ValueError("insufficient or inconsistent samples")
    edges = [0.] + [(a[0]+b[0])/2 for a, b in zip(samples, samples[1:])] + [end]
    energy = math.fsum((hi-lo)*w for lo, hi, (_, w) in zip(edges, edges[1:], samples))
    if not math.isclose(energy, row["energy_j"], rel_tol=1e-8):
        raise ValueError("integrated energy does not match archived trace")


def summarize(directory):
    orders = set()
    devices = set()
    runs = []
    for seed in range(200, 206):
        data = json.loads((directory / f"{seed}.json").read_text())
        devices.add(data["uuid"])
        order = tuple(r["mode"] for r in data["rows"])
        orders.add(order)
        if data["seed"] != seed or data["calls"] != 3200 or len(order) != 3:
            raise ValueError("wrong session or workload")
        rows = {r["mode"]: r for r in data["rows"]}
        for mode, r in rows.items():
            if not r["passed"] or not r["valid"] or not 0 < r["energy_j"] < math.inf:
                raise ValueError("invalid measurement")
            if mode != "isolated":
                check_trace(r)
            elif r["trace"] or r["sample_count"]:
                raise ValueError("unexpected counter polling")
        isolated, fallback, shadow = (rows[m] for m in ("isolated", "fallback", "shadow"))
        runs.append(dict(seed=seed, order=order,
                         separate_window_difference=fallback["energy_j"]/isolated["energy_j"]-1,
                         same_window_difference=shadow["energy_j"]/shadow["counter_delta_j"]-1,
                         runtime_difference=fallback["duration_s"]/isolated["duration_s"]-1))
    if len(devices) != 1 or orders != set(permutations(("isolated", "fallback", "shadow"))):
        raise ValueError("unbalanced orders or different GPUs")
    result = dict(uuid=devices.pop(), sessions=runs)
    for k in ("same_window_difference", "separate_window_difference", "runtime_difference"):
        values = [abs(r[k]) for r in runs]
        result[k] = dict(median_absolute=median(values), maximum_absolute=max(values))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    (args.directory / "meter-report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["same_window_difference"])
