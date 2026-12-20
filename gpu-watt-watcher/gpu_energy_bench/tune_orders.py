"""Measure exact orders on a fixed real tensor network before switching."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from .tensorcontract_calibration import _real_measurements, _shortlist, held_out_workloads


def select(rounds, margin=0.05):
    if len(rounds) < 3 or not 0 <= margin < 1:
        raise ValueError("use at least three rounds and a fractional margin")
    names = set(rounds[0])
    if any(set(r) != names for r in rounds) or "repeat-default" not in names:
        raise ValueError("missing paired measurements")
    if any(not (0 < x < np.inf) for r in rounds for x in r.values()):
        raise ValueError("invalid energy")
    noise = max(max(r["default"]/r["repeat-default"], r["repeat-default"]/r["default"]) - 1
                for r in rounds)
    threshold = max(margin, 2 * noise)
    eligible = [name for name in sorted(names - {"default", "repeat-default"})
                if all(min(r["default"], r["repeat-default"]) > (1 + threshold) * r[name]
                       for r in rounds)]
    chosen = min(eligible, key=lambda n: sum(r[n] for r in rounds), default="default")
    return dict(chosen=chosen, noise=noise, threshold=threshold, joules_per_call=rounds)


def tune(network, *, name="custom", gpu=0, trials=3, seconds=2.0, dtype="float32"):
    """Return a reusable plan and evidence for this exact input network."""
    import torch
    if trials < 3 or not np.isfinite(seconds) or seconds < 1:
        raise ValueError("use at least three trials of at least one second")
    if any(np.iscomplexobj(node.data) or node.data is None for node in network.nodes.values()):
        raise ValueError("provide real, bound tensor data")
    _, plans, _ = _shortlist(network, dtype, None)
    lookup = {p.name: p for p in plans}
    lookup["default"] = plans[0]
    rounds, raw = [], []
    for trial in range(trials):
        rows = _real_measurements("tune", [(name, network)], "torch", dtype, gpu,
                                  0, 3, 0.1, seconds, trial=trial)
        energies = {}
        for row in rows:
            if not row.correctness_valid or not row.measurement_valid:
                raise RuntimeError(f"invalid trial for {row.plan_name}")
            key = "default" if row.plan_name == plans[0].name else row.plan_name
            energies[key] = row.energy_per_contraction_joules
            raw.append(asdict(row))
        rounds.append(energies)
    if len({r["measurement_method"] for r in raw}) != 1:
        raise RuntimeError("energy method changed during tuning")
    decision = select(rounds)
    plan = lookup[decision["chosen"]]
    # Search uses a FLOP-only prior. Never expose those scores as joules.
    clean = dict(estimated_energy_joules=None, energy_profile_id=None)
    plan = replace(plan, steps=tuple(replace(s, **clean) for s in plan.steps), **clean)
    decision.update(workload=name, gpu_uuid=str(torch.cuda.get_device_properties(gpu).uuid),
                    order=[(s.left, s.right) for s in plan.steps], measurements=raw)
    return plan, decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = []
    for name, network in held_out_workloads():
        _, result = tune(network, name=name, gpu=args.gpu)
        evidence.append(result)
        print(name, result["chosen"], result["noise"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(evidence, indent=2))
