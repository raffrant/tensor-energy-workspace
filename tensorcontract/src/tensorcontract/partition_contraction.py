"""Cache-sized open-index partitions for dense PyTorch inference contractions."""
from dataclasses import dataclass
from itertools import product
from math import ceil, prod, isqrt

from .cache_partition import capacity
from .ir import TensorKind, TensorNetwork
from .planner import PlanConstraints, plan_contraction, build_ordered_plan


@dataclass(frozen=True)
class Schedule:
    axis: str | None
    width: int
    tiles: int
    active_bytes: int
    steps: tuple
    signature: tuple
    second_axis: str | None = None
    second_width: int = 0


def _signature(net):
    if (len(net.nodes) < 2 or len(set(net.open_indices)) != len(net.open_indices)
            or not set(net.open_indices) <= {i for n in net.nodes.values() for i in n.indices}
            or net.scalar != 1 or len(net.indices) > 52):
        raise ValueError("need a dense unit-scale network with unique open indices")
    if any(n.kind != TensorKind.DENSE or len(n.indices) != len(set(n.indices))
           or name.startswith("_t") or not set(n.indices) <= net.indices.keys()
           for name, n in net.nodes.items()):
        raise ValueError("unsupported node, index or reserved temporary name")
    return (tuple((k, v.dimension) for k, v in net.indices.items()),
            tuple((k, tuple(v.indices)) for k, v in net.nodes.items()), tuple(net.open_indices))


def plan(net: TensorNetwork, model=None, *, order=None):
    """Keep the original elimination tree. Count distinct inputs and step outputs."""
    signature = _signature(net)
    dims = dict(signature[0])
    constraints = PlanConstraints(precision_bytes=4)
    steps = (plan_contraction(net, constraints).selected.steps if order is None else
             build_ordered_plan(net, order, constraints=constraints).steps)
    labels = [n.indices for n in net.nodes.values()]+[s.output_indices for s in steps]
    sizes = [4*prod(dims[i] for i in ids) for ids in labels]
    total = sum(sizes)
    whole = Schedule(None, 0, 1, total, steps, signature)
    if model is None or total <= (budget := capacity(model)):
        return whole
    choices = []
    for axis in net.open_indices:
        extent = dims[axis]
        fixed = sum(s for s, ids in zip(sizes, labels) if axis not in ids)
        per = (total-fixed)//extent
        limit = (budget-fixed)//per
        if limit < 1:
            continue
        align = 32 if limit >= 32 else 1
        limit = limit//align*align
        count = ceil(extent/limit)
        width = ceil(extent/(count*align))*align
        choices.append(Schedule(axis, width, ceil(extent/width), fixed+width*per, steps, signature))
    if choices:
        return min(choices, key=lambda p: (p.tiles, p.active_bytes))
    # With large GEMMs neither complete input may fit. Split both free
    # dimensions, keeping K intact so no partial sums are needed.
    if len(steps) == 1 and len(net.open_indices) == 2:
        a, b = labels[:2]
        if (len(a) == len(b) == 2 and a[1] == b[0] and
                set(net.open_indices) == {a[0], b[1]} and len(set(a+b)) == 3):
            m, k, n = dims[a[0]], dims[a[1]], dims[b[1]]
            # r*k + k*c + r*c <= budget / sizeof(float)
            side = isqrt(k*k+budget//4)-k
            if side > 0:
                align = 32 if side >= 32 else 1
                side = side//align*align
                r, c = min(m, side), min(n, side)
                return Schedule(a[0], r, ceil(m/r)*ceil(n/c), 4*(r*k+k*c+r*c),
                                steps, signature, b[1], c)
    return whole


def bind(net, schedule, operands):
    """Return a zero-argument executor with live inputs and reusable output."""
    return bind_options(net, (schedule,), operands)[schedule]


def bind_options(net, schedules, operands):
    """Reuse the same output allocation across alternative schedules."""
    schedules = tuple(schedules)
    if not schedules or operands.keys() != net.nodes.keys() or not operands:
        raise ValueError("missing plans or operands")
    first = next(iter(operands.values()))
    result = first.new_empty(tuple(net.indices[k].dimension for k in net.open_indices))
    return {p: _bind(net, p, operands, result) for p in schedules}


def _bind(net, schedule, operands, result):
    import torch

    if schedule.signature != _signature(net) or operands.keys() != net.nodes.keys():
        raise ValueError("network or bindings changed")
    dims = dict(schedule.signature[0])
    labels = dict(schedule.signature[1])
    output = schedule.signature[2]
    first = next(iter(operands.values()))
    for name, t in operands.items():
        if (tuple(t.shape) != tuple(dims[i] for i in labels[name]) or t.device != first.device
                or t.dtype != torch.float32 or not t.is_contiguous() or t.requires_grad):
            raise ValueError("expected contiguous same-device FP32 inference tensors")
    axis = schedule.axis
    if axis is not None and (axis not in output or schedule.width <= 0):
        raise ValueError("invalid output partition")

    codes = {k: i for i, k in enumerate(dims)}
    fixed, local = [], []
    for s in schedule.steps:
        a, b = labels[s.left], labels[s.right]
        z = tuple(s.output_indices)
        labels[s.output] = z
        mm = (len(a) in (2, 3) and len(a) == len(b) and a[:-2] == b[:-2]
              and a[-1] == b[-2] and a[-1] not in z and z == a[:-1]+b[-1:]
              and len(set(a+b)) == len(a)+1)
        op = (torch.mm if len(a) == 2 else torch.bmm) if mm else None
        ids = tuple([codes[k] for k in indices] for indices in (a, b, z))
        (fixed if axis is not None and axis not in z else local).append((s, op, ids))

    def execute(ops, live, dest=None):
        for s, op, (ai, bi, zi) in ops:
            a, b = live.pop(s.left), live.pop(s.right)
            if op and dest is not None and s is schedule.steps[-1] and labels[s.output] == output:
                op(a, b, out=dest)
                return
            live[s.output] = op(a, b) if op else torch.einsum(a, ai, b, bi, zi)
        if dest is not None:
            last = schedule.steps[-1].output
            value = live[last]
            if labels[last] != output:
                value = value.permute(tuple(labels[last].index(i) for i in output))
            dest.copy_(value)

    shared = {k: t for k, t in operands.items() if axis is not None and axis not in labels[k]}
    chunks = []
    cuts = [(axis, schedule.width), (schedule.second_axis, schedule.second_width)]
    ranges = [range(0, dims[i], width) if i is not None else (0,) for i, width in cuts]
    if schedule.second_axis is not None:
        shared = {}

    def view(t, ids, starts):
        for (i, width), start in zip(cuts, starts):
            if i in ids:
                t = t.narrow(ids.index(i), start, min(width, dims[i]-start))
        return t

    for starts in product(*ranges):
        parts = {k: view(t, labels[k], starts) for k, t in operands.items() if k not in shared}
        chunks.append((parts, view(result, output, starts)))

    def run():
        common = shared.copy()
        execute(fixed, common)
        for parts, dest in chunks:
            execute(local, {**common, **parts}, dest)
        return result
    return run


def select(net, policy, *, machine, sms, l2, mains, state, order=None):
    """Choose tiled execution only for the measured topology, order and power state."""
    import json
    whole = plan(net, order=order)
    keys = ("gpu_uuid", "torch", "cuda_runtime", "driver", "power_limit_w")
    if (policy["schema"] != "contraction-policy-v1" or mains is not True
            or state not in ("power_capped", "unconstrained")
            or policy["sms"] != sms or policy["l2_bytes"] != l2
            or any(k not in machine or machine[k] != policy["machine"][k] for k in keys)):
        return whole
    signature = json.loads(json.dumps(whole.signature))
    pairs = [[s.left, s.right] for s in whole.steps]
    matching = [c for c in policy["cases"].values()
                if c["signature"] == signature and c["order"] == pairs]
    if len(matching) != 1 or state not in matching[0]["supported"]:
        return whole
    case = matching[0]
    tiled = plan(net, policy["model"], order=order)
    observations = case["pairs"]
    matched = [p for p in observations if p["state"] == state]
    if ((case["axis"], case["width"], case["tiles"]) != (tiled.axis, tiled.width, tiled.tiles)
            or tiled.second_axis is not None or tiled.active_bytes > l2
            or len(observations) not in (6, 10)
            or [p["block"] for p in observations] != list(range(len(observations)))
            or len(matched) < 3 or {p["baseline_first"] for p in matched} != {False, True}
            or not all(0 < p["saving"] < 1 for p in observations)
            or not all(p["saving"] > .05 and 0 < p["latency_ratio"] <= 1.05 for p in matched)):
        return whole
    return tiled


def matrix_network(left, right):
    """Build a dense GEMM or equal-batch BMM network and named bindings."""
    from .ir import Index, TensorNode

    if (left.ndim not in (2, 3) or left.ndim != right.ndim or left.shape[:-2] != right.shape[:-2]
            or left.shape[-1] != right.shape[-2]):
        raise ValueError("expected (M,K) × (K,N) with an optional common batch")
    a, b, out = ("bij", "bjk", "bik") if left.ndim == 3 else ("ik", "kj", "ij")
    network = TensorNetwork(open_indices=tuple(out))
    for name, ids, value in (("0", a, left), ("1", b, right)):
        for i, size in zip(ids, value.shape):
            network.add_index(Index(i, size))
        network.add_node(TensorNode(name, tuple(ids)))
    return network, {"0": left, "1": right}
