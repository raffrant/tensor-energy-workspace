"""Dense contraction search and lowering. CUDA resource binding belongs to the caller."""
from dataclasses import dataclass, replace
from itertools import product
from math import ceil, prod

from .cache_partition import capacity
from .partition_contraction import Schedule, plan
from .planner import PlanConstraints, plan_contraction

MODES = ("fp32", "tf32", "fp16")


@dataclass(frozen=True)
class Candidate:
    schedule: Schedule
    precision: str
    placement: str
    sms: int

    def spec(self):
        p = self.schedule
        return dict(order=[[s.left, s.right] for s in p.steps], axis=p.axis, width=p.width,
                    tiles=p.tiles, precision=self.precision, placement=self.placement, sms=self.sms)


def orders(net, extra=()):
    """Include the planner, both folds, and optional application-specific trees."""
    result = plan_contraction(net, PlanConstraints(precision_bytes=4))
    seen = set()
    for tree in (result.selected, *result.candidates):
        seen.add(tuple((s.left, s.right) for s in tree.steps))
    keys = list(net.nodes)
    for reverse in (False, True):
        seq = keys[::-1] if reverse else keys
        fold = []
        prev = seq[0]
        for i, key in enumerate(seq[1:]):
            fold.append((key, prev) if reverse else (prev, key))
            prev = f"_t{i}"
        seen.add(tuple(fold))
    for order in extra:
        seen.add(tuple(tuple(pair) for pair in order))
    default = tuple((s.left, s.right) for s in result.selected.steps)
    return [default, *sorted(seen-{default})]


def variants(whole, budget, itemsize, max_tiles):
    yield whole
    dims = dict(whole.signature[0])
    labels = [v for _, v in whole.signature[1]]+[s.output_indices for s in whole.steps]
    sizes = [itemsize*prod(dims[k] for k in ids) for ids in labels]
    for axis in whole.signature[2]:
        extent = dims[axis]
        fixed = sum(s for s, ids in zip(sizes, labels) if axis not in ids)
        per = (sum(sizes)-fixed)//extent
        if budget <= fixed:
            continue
        minimum = max(2, ceil(extent/max(1, (budget-fixed)//per)))
        widths = set()
        for parts in (minimum, 2*minimum):
            width = ceil(extent/(parts*32))*32
            count = ceil(extent/width)
            if 1 < count <= max_tiles and width not in widths:
                widths.add(width)
                yield replace(whole, axis=axis, width=width, tiles=count, active_bytes=fixed+per*width)


def candidates(net, model, sms, *, modes=MODES, extra_orders=(), max_tiles=16):
    counts = tuple(sorted(set(sms), reverse=True))
    modes = tuple(dict.fromkeys(modes))
    if (not counts or any(type(n) is not int or n <= 0 for n in counts)
            or not modes or not set(modes) <= set(MODES) or max_tiles < 1):
        raise ValueError("invalid joint search options")
    budget = capacity(model)
    for order in orders(net, extra_orders):
        whole = plan(net, order=order)
        for mode in modes:
            for p in variants(whole, budget, 2 if mode == "fp16" else 4, max_tiles):
                # Full and reusable workspaces coincide without a tiled intermediate.
                placements = ["stage"]
                if p.axis and any(p.axis in s.output_indices for s in p.steps[:-1]):
                    placements.append("tile")
                for place, count in product(placements, counts):
                    yield Candidate(p, mode, place, count)


def workspace_bytes(candidate):
    """Explicit allocations beyond caller-owned FP32 inputs. Vendor scratch excluded."""
    p = candidate.schedule
    dims = dict(p.signature[0])
    def size(ids, local=False):
        return prod(p.width if local and k == p.axis else dims[k] for k in ids)
    half = candidate.precision == "fp16"
    mem = 4*size(p.signature[2])
    if half:
        mem += 2*(sum(size(ids) for _, ids in p.signature[1])+size(p.signature[2]))
    mem += (2 if half else 4)*sum(size(s.output_indices, candidate.placement == "tile")
                                 for s in p.steps[:-1])
    return mem


def bind(candidate, operands):
    """Lower into a sequence of live buffer views, including per-call conversion.

    The caller must set math mode and select the appropriate execution stream.
    """
    import torch

    p = candidate.schedule
    dims, labels, output = p.signature
    dims, labels = dict(dims), dict(labels)
    if (candidate.placement not in ("stage", "tile") or candidate.precision not in MODES
            or not operands or operands.keys() != labels.keys() or p.second_axis is not None):
        raise ValueError("invalid candidate or operands")
    first = next(iter(operands.values()))
    def shape(ids, local=False):
        return tuple(p.width if local and i == p.axis else dims[i] for i in ids)
    for k, x in operands.items():
        if (x.device != first.device or x.dtype != torch.float32 or tuple(x.shape) != shape(labels[k])
                or not x.is_contiguous() or x.requires_grad):
            raise ValueError("expected contiguous same-device FP32 inference tensors")
    half = candidate.precision == "fp16"
    dtype = torch.float16 if half else torch.float32
    result = first.new_empty(shape(output))
    dest = torch.empty_like(result, dtype=dtype) if half else result
    storage = {k: torch.empty_like(x, dtype=dtype) if half else x for k, x in operands.items()}
    casts = [(storage[k], x) for k, x in operands.items()] if half else []
    codes = {k: i for i, k in enumerate(dims)}
    local = candidate.placement == "tile"
    slices = [(0, 0)] if p.axis is None else [
        (i, min(p.width, dims[p.axis]-i)) for i in range(0, dims[p.axis], p.width)]
    shared, stages = [], []

    def view(k, start, length):
        t = storage[k]
        if p.axis not in labels[k]:
            return t
        pos = 0 if local and k not in operands and k != p.steps[-1].output else start
        return t.narrow(labels[k].index(p.axis), pos, length)

    for step in p.steps:
        a, b = labels[step.left], labels[step.right]
        final = step is p.steps[-1]
        z = output if final else step.output_indices
        labels[step.output] = z
        storage[step.output] = dest if final else first.new_empty(shape(z, local), dtype=dtype)
        canonical = (len(a) in (2, 3) and len(a) == len(b) and a[:-2] == b[:-2]
                     and a[-1] == b[-2] and a[-1] not in z and z == a[:-1]+b[-1:]
                     and len(set(a+b)) == len(a)+1)
        op = (torch.mm if len(a) == 2 else torch.bmm) if canonical else None
        ids = tuple([codes[k] for k in indices] for indices in (a, b, z))
        invariant = p.axis is not None and p.axis not in z
        calls = [(op, ids, view(step.left, i, n), view(step.right, i, n), view(step.output, i, n))
                 for i, n in (slices[:1] if invariant else slices)]
        if invariant:
            shared.extend(calls)
        else:
            stages.append(calls)
    program = shared+[call for group in (zip(*stages) if local else stages) for call in group]

    def run():
        for dst, src in casts:
            dst.copy_(src)
        for op, (ai, bi, zi), x, y, out in program:
            if op is not None:
                op(x, y, out=out)
            else:
                out.copy_(torch.einsum(x, ai, y, bi, zi))
        if half:
            result.copy_(dest)
        return result
    return run


def energy_features(candidate, total_sms, l2_bytes):
    """Dimensionless plan descriptors independent of node names and device IDs."""
    from math import log2
    p = candidate.schedule
    dims, inputs, output = p.signature
    dims, labels = dict(dims), dict(inputs)
    size = lambda ids: prod(dims[i] for i in ids)
    half = candidate.precision == "fp16"
    work = traffic = launches = 0
    for step in p.steps:
        a, b = labels[step.left], labels[step.right]
        z = step.output_indices
        labels[step.output] = z
        repeat = p.tiles if p.axis in z else 1
        launches += repeat
        work += 2*size(set(a+b))
        traffic += (2 if half else 4)*sum(
            size(ids)*(1 if p.axis in ids else repeat) for ids in (a, b, z))
    casts = 6*(sum(size(ids) for _, ids in inputs)+size(output)) if half else 0
    traffic += casts
    return dict(log_intensity=log2(1+work/traffic),
                log_traffic=log2(1+traffic/l2_bytes),
                log_workspace=log2(1+workspace_bytes(candidate)/l2_bytes),
                log_launches=log2(launches), cast_fraction=casts/traffic,
                sm_fraction=candidate.sms/total_sms, tile=float(candidate.placement == "tile"),
                tf32=float(candidate.precision == "tf32"), fp16=float(half))
