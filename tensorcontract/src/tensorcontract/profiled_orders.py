"""Generate bounded order candidates and prepare reusable Torch execution."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .backend import execute_torch
from .ir import Index, TensorNetwork, TensorNode
from .planner import (ContractionPlan, PlanConstraints, _energy_beam,
                      build_ordered_plan, plan_contraction)


def order(plan):
    return tuple((s.left, s.right) for s in plan.steps)


def candidates(network, *, baseline=None, count=5, max_intermediate_bytes=256 << 20):
    """Preserve the caller's order, restrict temporary sizes and avoid duplicate paths."""
    network.validate()
    if len(network.nodes) < 2 or count < 2 or max_intermediate_bytes < 4:
        raise ValueError("need two or more tensors, two candidates and a positive memory limit")
    if any(name.startswith("_t") for name in network.nodes):
        raise ValueError("node names starting with _t are reserved")
    if not np.isrealobj(network.scalar) or not math.isfinite(network.scalar):
        raise ValueError("a finite real scalar is required")
    if any(n.data.dtype != np.float32 or not np.isfinite(n.data).all() for n in network.nodes.values()):
        raise ValueError("expected finite float32 arrays")
    limits = PlanConstraints(precision_bytes=4, max_memory_bytes=max_intermediate_bytes)
    result = plan_contraction(network, limits)
    original = order(result.selected) if baseline is None else tuple(map(tuple, baseline))
    base = build_ordered_plan(network, original, "baseline", limits)
    options = list(result.candidates)
    if len(network.nodes) <= 8:
        options.extend(_energy_beam(network, limits))
    plans = {"baseline": base}
    seen = {original}
    for path in sorted(options, key=lambda p: (p.total_flops, p.estimated_bytes_moved)):
        pairs = order(path)
        if pairs in seen or path.total_flops > 10 * base.total_flops:
            continue
        seen.add(pairs)
        name = f"order-{len(plans)}"
        plans[name] = build_ordered_plan(network, pairs, name, limits)
        if len(plans) == count:
            break
    return plans


def describe(network, plans):
    """No tensor contents cross the profiler process boundary."""
    return dict(dimensions={k: int(v.dimension) for k, v in network.indices.items()},
                nodes={k: n.indices for k, n in network.nodes.items()},
                open_indices=network.open_indices, scalar=float(network.scalar),
                orders={name: order(plan) for name, plan in plans.items()})


def surrogate(spec):
    net = TensorNetwork(open_indices=tuple(spec["open_indices"]), scalar=spec["scalar"])
    rng = np.random.default_rng(42)
    for k, size in spec["dimensions"].items():
        net.add_index(Index(k, size))
    for k, labels in spec["nodes"].items():
        shape = tuple(net.indices[x].dimension for x in labels)
        net.add_node(TensorNode(k, tuple(labels), data=rng.standard_normal(shape, dtype=np.float32)))
    return net


@dataclass
class PreparedOrder:
    network: TensorNetwork
    plan: ContractionPlan
    bindings: dict
    evidence: dict

    def __call__(self):
        return execute_torch(self.network, self.plan, self.bindings)


def bind(network, device):
    """Take a private, contiguous snapshot for repeated calls on fixed operands."""
    import torch
    return {k: torch.tensor(np.ascontiguousarray(v.data).reshape(v.data.shape), device=device)
            for k, v in network.nodes.items()}
