"""L2-aware partitioning for independent FP32 multiply-add chains."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Plan:
    elements: int
    steps: int
    tile: int

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in (self.elements, self.steps, self.tile)):
            raise ValueError("positive integer dimensions required")
        if self.tile > self.elements:
            raise ValueError("oversized tile")

    @property
    def tiles(self):
        return (self.elements+self.tile-1)//self.tile

    @property
    def active_bytes(self):
        return 16*self.tile

    def slices(self):
        for start in range(0, self.elements, self.tile):
            yield slice(start, min(start+self.tile, self.elements))


def capacity(model):
    """Use the lower shoulder of the fitted transition across available states."""
    l2 = model["l2_bytes"]
    if model["schema"] != "cache-model-v1" or type(l2) is not int or l2 <= 0:
        raise ValueError("invalid cache model")
    limits = [1.]
    for curves in [model["curves"], *model.get("by_state", {}).values()]:
        curve = curves["repeat"]
        if "center_l2" in curve:
            center, width = curve["center_l2"], curve["width_l2"]
            if not (0 < center < math.inf and 0 < width < math.inf and center > 2*width):
                raise ValueError("invalid transition")
            limits.append(center-2*width)
    if len(limits) == 1:
        raise ValueError("no fitted transition")
    return int(l2*min(limits))


def propose(model, elements, steps):
    """Balance aligned contiguous chunks to avoid a short final launch."""
    whole = Plan(elements, steps, elements)
    limit = capacity(model)//(16*256)*256
    if not limit:
        raise ValueError("capacity below one aligned tile")
    if elements <= limit:
        return whole
    count = (elements+limit-1)//limit
    tile = (elements+count*256-1)//(count*256)*256
    return Plan(elements, steps, tile)


def bind(plan, x, weight, bias):
    """Prepare a fixed-storage runner. Its output is overwritten on each call."""
    return bind_options([plan], x, weight, bias)[plan]


def bind_options(plans, x, weight, bias):
    """Prepare interchangeable tile schedules with one shared output allocation."""
    import torch

    plans = tuple(plans)
    if not plans or any(p.steps != plans[0].steps or p.elements != plans[0].elements for p in plans):
        raise ValueError("plans must execute the same chain")
    plan = plans[0]

    if (x.numel() != plan.elements or any(
            t.shape != x.shape or t.device != x.device or t.dtype != torch.float32
            or t.layout != torch.strided or not t.is_contiguous() or t.requires_grad
            for t in (x, weight, bias))):
        raise ValueError("need matching contiguous FP32 inference tensors")
    output = torch.empty_like(x)
    flat = [t.view(-1) for t in (x, weight, bias, output)]
    return {p: _runner(p, flat, output) for p in plans}


def _runner(plan, flat, output):
    import torch
    chunks = [tuple(t[s] for t in flat) for s in plan.slices()]

    def run():
        for a, w, b, y in chunks:
            torch.addcmul(b, a, w, out=y)
            for _ in range(1, plan.steps):
                torch.addcmul(b, y, w, out=y)
        return output

    return run


def select(policy, elements, steps, *, machine, sms, l2, mains, state):
    """Select a validated partition only in its measured operating context."""
    whole = Plan(elements, steps, elements)
    keys = ("gpu_uuid", "torch", "cuda_runtime", "driver", "power_limit_w")
    if (policy["schema"] != "partition-policy-v1" or mains is not True
            or state not in ("power_capped", "unconstrained")
            or policy["sms"] != sms or policy["l2_bytes"] != l2
            or any(k not in machine or machine[k] != policy["machine"][k] for k in keys)):
        return whole
    cases = [c for c in policy["cases"] if (c["elements"], c["steps"]) == (elements, steps)]
    if len(cases) != 1 or state not in cases[0]["supported"]:
        return whole
    case = cases[0]
    plan = Plan(elements, steps, case["tile"])
    pairs = case["pairs"]
    matched = [p for p in pairs if p["state"] == state]
    if (plan.tiles != case["tiles"] or plan.active_bytes > min(l2, policy["capacity"])
            or len(pairs) not in ((6, 10) if steps == 8 else (6,))
            or [p["block"] for p in pairs] != list(range(len(pairs)))
            or len(matched) < 3 or {p["baseline_first"] for p in matched} != {False, True}
            or not all(0 < p["saving"] < 1 for p in pairs)
            or not all(p["saving"] > .05 and 0 < p["latency_ratio"] <= 1.05 for p in matched)):
        return whole
    return plan
