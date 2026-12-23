"""Compare a polling study with an independently logged GPU board power trace."""
import argparse
from bisect import bisect_right
import csv
import json
import math
from pathlib import Path
from statistics import median

from .polling_study import summarize


def read_trace(path, uuid):
    times, watts = [], []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["gpu_uuid"] != uuid or row["scope"] != "gpu_board":
                raise ValueError("reference must cover the same GPU board, not the node or outlet")
            t, p = int(row["utc_ns"]), float(row["watts"])
            if (times and t <= times[-1]) or not 0 <= p < math.inf:
                raise ValueError("invalid or unordered reference readings")
            times.append(t)
            watts.append(p)
    if len(times) < 2:
        raise ValueError("empty reference")
    return times, watts


def integrate(trace, start, end, gap_ns):
    """Piecewise linear interpolation with no extrapolation across missing coverage."""
    times, watts = trace
    if not times[0] <= start < end <= times[-1]:
        raise ValueError("reference does not bracket the window")
    energy = 0.
    for i in range(bisect_right(times, start)-1, len(times)-1):
        left, right = times[i:i+2]
        if left >= end:
            break
        if right-left > gap_ns:
            raise ValueError("reference sample gap")
        a, b = max(start, left), min(end, right)
        slope = (watts[i+1]-watts[i])/(right-left)
        energy += (b-a)*1e-9*(watts[i]+slope*((a-left)+(b-left))/2)
    if not 0 < energy < math.inf:
        raise ValueError("invalid reference energy")
    return energy


def compare(study, trace, *, meter_id, uncertainty_pct, sync_ms, max_gap_ms):
    summarize(study)
    if study.get("schema") != "polling-study-v1" or study.get("scope") != "gpu_board":
        raise ValueError("expected GPU board study")
    if (not meter_id.strip() or not 0 <= uncertainty_pct < 100
            or not 0 <= sync_ms < math.inf or not 0 < max_gap_ms < math.inf):
        raise ValueError("invalid reference metadata")
    margin, gap = math.ceil(sync_ms*1e6), int(max_gap_ms*1e6)
    errors, output = {}, []
    last = -1
    for row in study["rows"]:
        a, b = row["start_ns"], row["end_ns"]
        if (a < last or b <= a or not 0 <= row["error"] <= .001
                or abs((b-a)*1e-9-row["seconds"]) > .001 or not math.isfinite(row["seconds"])):
            raise ValueError("overlap, clock discontinuity or invalid workload")
        last = b
        ref = integrate(trace, a, b, gap)
        # Nonnegative power bounds any window whose two edges shift by at most margin.
        lo = integrate(trace, a+margin, b-margin, gap)*(1-uncertainty_pct/100)
        hi = integrate(trace, a-margin, b+margin, gap)*(1+uncertainty_pct/100)
        for key in ("counter_j", "sampled_j"):
            energy = row[key]
            if energy is None:
                continue
            if not 0 < energy < math.inf:
                raise ValueError("invalid energy")
            bias = energy/ref-1
            errors.setdefault(row["mode"]+"/"+key, []).append(bias)
            output.append(dict(block=row["block"], mode=row["mode"], method=key,
                               reference_j=ref, low_j=lo, high_j=hi, observed_j=energy,
                               relative_error=bias, inside_envelope=lo <= energy <= hi))
    metrics = {k: dict(windows=len(v), median_bias=median(v),
                       median_absolute_error=median(map(abs, v)), worst_absolute_error=max(map(abs, v)))
               for k, v in errors.items()}
    return dict(meter_id=meter_id, gpu_uuid=study["gpu_uuid"], scope="gpu_board",
                uncertainty_pct=uncertainty_pct, sync_ms=sync_ms, max_gap_ms=max_gap_ms,
                metrics=metrics, comparisons=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--meter-id", required=True)
    for name in ("uncertainty-pct", "sync-ms", "max-gap-ms"):
        parser.add_argument("--"+name, type=float, required=True)
    args = vars(parser.parse_args())
    data = json.loads(args.pop("study").read_text())
    trace = read_trace(args.pop("trace"), data["gpu_uuid"])
    print(json.dumps(compare(data, trace, **args), indent=2, allow_nan=False))
