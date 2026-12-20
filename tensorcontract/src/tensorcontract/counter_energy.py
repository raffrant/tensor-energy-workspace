"""Portable GPU Watt Watcher inference and measured workload selection."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Mapping, Any


def estimate_joules(model: Mapping[str, Any], *, seconds: float,
                    features: Mapping[str, float], gpu_uuid: str, architecture: str) -> float:
    """Estimate board energy for a profiled call, restricted to calibrated devices."""
    if model["schema"] != "board-power-ridge-v1":
        raise ValueError("unsupported counter profile")
    if model["device_architectures"].get(gpu_uuid) != architecture:
        raise ValueError("uncalibrated GPU, collect on this device before deployment")
    if not 0 < seconds < math.inf:
        raise ValueError("expected finite positive seconds per call")
    score = model["log_watts"]
    for term in model["terms"]:
        value = features.get(term["key"])
        if value is None or not 0 <= value < math.inf or not 0 < term["scale"] < math.inf:
            raise ValueError(f"invalid or unavailable feature {term['key']}")
        transformed = math.log1p(value / seconds if term["rate"] else value)
        z = (transformed - term["center"]) / term["scale"]
        if not math.isfinite(z):
            raise ValueError("invalid transform")
        score += term["weight"] * max(-3., min(3., z))
    if not math.isfinite(score):
        raise ValueError("invalid log power")
    return seconds * math.exp(score)


def shortlist(model, candidates, *, gpu_uuid, architecture, baseline, count=3):
    """Prioritize profiled orders for confirmation. Always retain a control."""
    if count < 2 or baseline not in candidates:
        raise ValueError("supply a baseline and room for a challenger")
    estimates = {name: estimate_joules(model, seconds=desc["seconds"], features=desc["features"],
                                      gpu_uuid=gpu_uuid, architecture=architecture)
                 for name, desc in candidates.items() if name != baseline}
    return [baseline, *sorted(estimates, key=estimates.get)[:count-1]]


def verified_choices(report, *, tolerance=None, max_ms=None, max_bytes=None, calls=1, setup_j=0.,
                     stable_only=False, gpu_uuid=None):
    """Select only observed savings inside the supplied application budgets."""
    if (type(calls) is not int or calls <= 0 or
            any(not 0 <= x < math.inf for x in (tolerance, max_ms, max_bytes, setup_j) if x is not None)):
        raise ValueError("invalid call count or budget")
    choices = []
    for case in report["decisions"]:
        if gpu_uuid is not None and case["gpu_uuid"] != gpu_uuid:
            continue
        options = []
        if (type(case["clean_controls"]) is not int or case["clean_controls"] < 3
                or case["noise"] is None or not 0 <= case["noise"] < math.inf):
            continue
        for alt in case["alternatives"]:
            matched = alt.get("matched_state")
            if matched is None:
                matched = (not case.get("mixed_states", True)
                           and case.get("power_states") in (["power_capped"], ["unconstrained"]))
            if stable_only and matched is not True:
                continue
            if (type(alt["pairs"]) is not int or not 3 <= alt["pairs"] <= case["clean_controls"]
                    or alt["max_error"] is None or not 0 <= alt["max_error"] < math.inf
                    or alt["worst_ms"] is None or not 0 < alt["worst_ms"] < math.inf
                    or (alt["peak_bytes"] is not None and not 0 <= alt["peak_bytes"] < math.inf)
                    or (tolerance is not None and alt["max_error"] > tolerance)
                    or (max_ms is not None and alt["worst_ms"] > max_ms)
                    or (max_bytes is not None and (alt["peak_bytes"] is None or alt["peak_bytes"] > max_bytes))):
                continue
            saving = alt["saved_j_per_call"]
            if not 0 < saving < math.inf or saving * calls <= setup_j:
                continue
            options.append(dict(**alt, net_joules_saved=saving*calls-setup_j,
                                first_profitable_call=math.floor(setup_j/saving)+1))
        if options:
            best = max(options, key=lambda a: a["net_joules_saved"])
            choices.append({**{k: v for k, v in case.items() if k != "alternatives"}, **best})
    return sorted(choices, key=lambda a: -a["net_joules_saved"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--tolerance", type=float)
    parser.add_argument("--max-ms", type=float)
    parser.add_argument("--max-bytes", type=int)
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--setup-j", type=float, default=0.)
    parser.add_argument("--stable-only", action="store_true", help="require the candidate and controls to share one known power state")
    parser.add_argument("--gpu-uuid", help="filter recommendations to one measured device")
    args = vars(parser.parse_args())
    report = json.loads(args.pop("report").read_text())
    print(json.dumps(verified_choices(report, **args), indent=2))
