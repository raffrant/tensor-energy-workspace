"""Explainable beam-search contraction planner with hardware-aware estimates."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from math import prod
from time import perf_counter

from .energy_calibration import EnergyProfile
from .ir import TensorNetwork


class MemoryBudgetError(MemoryError):
    """Raised when no exact slicing policy can meet the requested budget."""


@dataclass(frozen=True)
class HardwareProfile:
    name: str = "generic-cpu"
    memory_bytes: int = 8 * 2**30
    bandwidth_bytes_s: float = 50e9
    peak_flops_s: float = 200e9
    kernel_launch_overhead_s: float = 0.0
    device: str = "cpu"
    host_device_bandwidth_bytes_s: float | None = None
    layout_bandwidth_bytes_s: float | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.device:
            raise ValueError("a hardware profile requires a name and device")
        if self.memory_bytes < 1:
            raise ValueError("hardware memory_bytes must be positive")
        if self.bandwidth_bytes_s <= 0.0 or self.peak_flops_s <= 0.0:
            raise ValueError("hardware bandwidth and compute rate must be positive")
        if self.kernel_launch_overhead_s < 0.0:
            raise ValueError("kernel launch overhead must be nonnegative")
        optional_bandwidths = (
            self.host_device_bandwidth_bytes_s,
            self.layout_bandwidth_bytes_s,
        )
        if any(value is not None and value <= 0.0 for value in optional_bandwidths):
            raise ValueError("optional hardware bandwidths must be positive")


@dataclass(frozen=True)
class PlanConstraints:
    max_memory_bytes: int | None = None
    max_intermediate_elements: int | None = None
    precision_bytes: int = 8
    beam_width: int = 32
    objective_flops_weight: float = 1.0
    objective_memory_weight: float = 1.0
    hardware: HardwareProfile = field(default_factory=HardwareProfile)
    exact: bool = True
    memory_budget_bytes: int | None = None
    energy_objective: bool = False
    energy_profile: EnergyProfile | None = None
    backend: str | None = None
    dtype: str | None = None

    def __post_init__(self) -> None:
        positive_optional = (
            self.max_memory_bytes,
            self.memory_budget_bytes,
            self.max_intermediate_elements,
        )
        if any(value is not None and value < 1 for value in positive_optional):
            raise ValueError("configured memory and element limits must be positive")
        if self.precision_bytes < 1:
            raise ValueError("precision_bytes must be positive")
        if self.energy_objective and self.energy_profile is None:
            raise ValueError("energy objective requires an energy profile")
        if self.energy_profile is not None:
            if self.backend is not None and self.energy_profile.backend != self.backend:
                raise ValueError(
                    f"energy profile backend {self.energy_profile.backend!r} is incompatible "
                    f"with planner backend {self.backend!r}"
                )
            if self.dtype is not None and self.energy_profile.dtype != self.dtype:
                raise ValueError(
                    f"energy profile dtype {self.energy_profile.dtype!r} is incompatible "
                    f"with planner dtype {self.dtype!r}"
                )


@dataclass(frozen=True)
class ContractionStep:
    left: str
    right: str
    output: str
    output_indices: tuple[str, ...]
    flops: int
    output_elements: int
    bytes_moved: int
    arithmetic_intensity: float
    shape_class: str
    estimated_input_bytes_read: int = 0
    estimated_output_bytes_written: int = 0
    estimated_temporary_bytes: int = 0
    estimated_peak_live_memory_bytes: int = 0
    estimated_kernel_count: int = 1
    estimated_host_device_transfer_bytes: int | None = None
    estimated_layout_transformation_bytes: int = 0
    estimated_layout_transformation_seconds: float | None = None
    estimated_runtime_seconds: float | None = None
    estimated_energy_joules: float | None = None
    energy_profile_id: str | None = None


@dataclass(frozen=True)
class ContractionPlan:
    name: str
    steps: tuple[ContractionStep, ...]
    total_flops: int
    peak_elements: int
    estimated_bytes_moved: int
    score: float
    exact: bool = True
    total_input_bytes_read: int = 0
    total_output_bytes_written: int = 0
    total_temporary_bytes: int = 0
    arithmetic_intensity: float = 0.0
    estimated_peak_live_memory_bytes: int = 0
    kernel_count: int = 0
    total_host_device_transfer_bytes: int | None = None
    total_layout_transformation_bytes: int = 0
    estimated_layout_transformation_seconds: float | None = None
    estimated_runtime_seconds: float | None = None
    estimated_energy_joules: float | None = None
    energy_profile_id: str | None = None
    memory_budget_bytes: int | None = None
    estimated_peak_memory_before_slicing: int = 0
    estimated_peak_memory_after_slicing: int = 0
    slicing_indices: tuple[str, ...] = ()
    slicing_dimensions: tuple[tuple[str, int], ...] = ()
    slicing_reason: str = "no memory budget configured"

    def report(self) -> str:
        lines = [
            f"plan={self.name} score={self.score:.3g} "
            f"estimated_flops={self.total_flops} peak_elements={self.peak_elements} "
            f"estimated_bytes={self.estimated_bytes_moved} "
            f"read_bytes={self.total_input_bytes_read} "
            f"write_bytes={self.total_output_bytes_written} "
            f"temporary_bytes={self.total_temporary_bytes} "
            f"arithmetic_intensity={self.arithmetic_intensity:.6g} "
            f"estimated_peak_live_bytes={self.estimated_peak_live_memory_bytes} "
            f"kernels={self.kernel_count} "
            f"host_device_bytes={self.total_host_device_transfer_bytes} "
            f"layout_bytes={self.total_layout_transformation_bytes} "
            f"estimated_runtime_seconds={self.estimated_runtime_seconds} "
            f"estimated_energy_joules={self.estimated_energy_joules} J "
            f"energy_profile_id={self.energy_profile_id} "
            f"memory_budget_bytes={self.memory_budget_bytes} "
            f"peak_before_slicing={self.estimated_peak_memory_before_slicing} "
            f"slicing_indices={self.slicing_indices} "
            f"peak_after_slicing={self.estimated_peak_memory_after_slicing} "
            f"slicing_reason={self.slicing_reason!r}"
        ]
        lines += [
            f"  {s.left} x {s.right} -> {s.output} {s.output_indices} "
            f"estimated_flops={s.flops} read_bytes={s.estimated_input_bytes_read} "
            f"write_bytes={s.estimated_output_bytes_written} "
            f"temporary_bytes={s.estimated_temporary_bytes} "
            f"peak_live_bytes={s.estimated_peak_live_memory_bytes} "
            f"kernels={s.estimated_kernel_count} AI={s.arithmetic_intensity:.2f} "
            f"host_device_bytes={s.estimated_host_device_transfer_bytes} "
            f"layout_bytes={s.estimated_layout_transformation_bytes} "
            f"layout_seconds={s.estimated_layout_transformation_seconds} "
            f"estimated_runtime_seconds={s.estimated_runtime_seconds} "
            f"estimated_energy_joules={s.estimated_energy_joules} J "
            f"energy_profile_id={s.energy_profile_id} "
            f"({s.shape_class})"
            for s in self.steps
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class PlanningResult:
    selected: ContractionPlan
    candidates: tuple[ContractionPlan, ...]
    planning_seconds: float


def _step(
    network: TensorNetwork,
    live: dict[str, tuple[str, ...]],
    left: str,
    right: str,
    number: int,
    constraints: PlanConstraints,
) -> ContractionStep:
    precision = constraints.precision_bytes
    ai, bi = live[left], live[right]
    others = set(network.open_indices)
    for key, inds in live.items():
        if key not in (left, right):
            others.update(inds)
    union = tuple(dict.fromkeys(ai + bi))
    # Keep precisely labels that are externally live or explicitly open. This
    # also sums a closed degree-one label as soon as its tensor participates.
    out = tuple(i for i in union if i in others)
    dims = network.indices
    contracted = [i for i in union if i not in out]
    flops = max(1, prod(dims[i].dimension for i in union))
    output_elements = max(1, prod(dims[i].dimension for i in out))
    input_elements = prod(dims[i].dimension for i in dict.fromkeys(ai)) + prod(dims[i].dimension for i in dict.fromkeys(bi))
    input_bytes = precision * input_elements
    output_bytes = precision * output_elements
    moved = input_bytes + output_bytes
    shared = [i for i in ai if i in bi]
    if not contracted:
        shape_class = "outer-product/elementwise"
    elif output_elements > flops // 2:
        shape_class = "output-dominated"
    elif shared and min((prod(dims[i].dimension for i in ai if i not in shared) or 1), (prod(dims[i].dimension for i in bi if i not in shared) or 1)) <= 2:
        shape_class = "skinny-GEMM"
    else:
        shape_class = "GEMM-like"
    profile = constraints.hardware
    runtime = max(
        flops / profile.peak_flops_s,
        moved / profile.bandwidth_bytes_s,
    ) + profile.kernel_launch_overhead_s
    live_elements = sum(
        max(1, prod(dims[index].dimension for index in dict.fromkeys(indices)))
        for indices in live.values()
    )
    energy = None if constraints.energy_profile is None else constraints.energy_profile.estimate(
        flops=flops, bytes_moved=moved, launches=1,
    )
    return ContractionStep(
        left=left,
        right=right,
        output=f"_t{number}",
        output_indices=out,
        flops=flops,
        output_elements=output_elements,
        bytes_moved=moved,
        arithmetic_intensity=flops / moved,
        shape_class=shape_class,
        estimated_input_bytes_read=input_bytes,
        estimated_output_bytes_written=output_bytes,
        estimated_temporary_bytes=0 if len(live) == 2 else output_bytes,
        estimated_peak_live_memory_bytes=(live_elements + output_elements) * precision,
        estimated_kernel_count=1,
        estimated_host_device_transfer_bytes=None,
        estimated_layout_transformation_bytes=0,
        estimated_layout_transformation_seconds=0.0,
        estimated_runtime_seconds=runtime,
        estimated_energy_joules=energy,
        energy_profile_id=(
            None if constraints.energy_profile is None
            else constraints.energy_profile.profile_id
        ),
    )


def _build_plan(
    name: str,
    steps: list[ContractionStep],
    peak_elements: int,
    score: float,
    exact: bool,
) -> ContractionPlan:
    total_flops = sum(step.flops for step in steps)
    total_input_bytes = sum(step.estimated_input_bytes_read for step in steps)
    total_output_bytes = sum(step.estimated_output_bytes_written for step in steps)
    total_traffic = total_input_bytes + total_output_bytes
    peak_live_bytes = max(
        (step.estimated_peak_live_memory_bytes for step in steps), default=0
    )
    return ContractionPlan(
        name=name,
        steps=tuple(steps),
        total_flops=total_flops,
        peak_elements=peak_elements,
        estimated_bytes_moved=sum(step.bytes_moved for step in steps),
        score=score,
        exact=exact,
        total_input_bytes_read=total_input_bytes,
        total_output_bytes_written=total_output_bytes,
        total_temporary_bytes=sum(step.estimated_temporary_bytes for step in steps),
        arithmetic_intensity=total_flops / total_traffic if total_traffic else 0.0,
        estimated_peak_live_memory_bytes=peak_live_bytes,
        kernel_count=sum(step.estimated_kernel_count for step in steps),
        total_host_device_transfer_bytes=None,
        total_layout_transformation_bytes=0,
        estimated_layout_transformation_seconds=0.0,
        estimated_runtime_seconds=sum(
            step.estimated_runtime_seconds or 0.0 for step in steps
        ),
        estimated_energy_joules=(
            None if any(step.estimated_energy_joules is None for step in steps)
            else sum(step.estimated_energy_joules or 0.0 for step in steps)
        ),
        energy_profile_id=next((step.energy_profile_id for step in steps), None),
        estimated_peak_memory_before_slicing=peak_live_bytes,
        estimated_peak_memory_after_slicing=peak_live_bytes,
    )


def _tensor_elements(
    network: TensorNetwork,
    indices: tuple[str, ...],
    sliced_indices: frozenset[str],
) -> int:
    return max(
        1,
        prod(
            1 if index in sliced_indices else network.indices[index].dimension
            for index in dict.fromkeys(indices)
        ),
    )


def _estimated_sliced_peak(
    network: TensorNetwork,
    plan: ContractionPlan,
    sliced_indices: frozenset[str],
    precision_bytes: int,
) -> int:
    """Estimate sequential slice working-set memory including accumulation."""
    live = {
        name: (node.indices, _tensor_elements(network, node.indices, sliced_indices))
        for name, node in network.nodes.items()
    }
    peak_elements = sum(elements for _, elements in live.values())
    for step in plan.steps:
        output_elements = _tensor_elements(
            network, step.output_indices, sliced_indices
        )
        peak_elements = max(
            peak_elements,
            sum(elements for _, elements in live.values()) + output_elements,
        )
        del live[step.left], live[step.right]
        live[step.output] = (step.output_indices, output_elements)
    slice_count = prod(network.indices[index].dimension for index in sliced_indices)
    if slice_count > 1:
        output_elements = max(
            1,
            prod(network.indices[index].dimension for index in network.open_indices),
        )
        peak_elements += output_elements
    return peak_elements * precision_bytes


def _apply_memory_policy(
    network: TensorNetwork,
    plan: ContractionPlan,
    constraints: PlanConstraints,
) -> ContractionPlan:
    from .liveness import analyze_plan_liveness

    peak_before = analyze_plan_liveness(plan).estimated_peak_live_memory_bytes
    budget = constraints.memory_budget_bytes
    if budget is None:
        return replace(
            plan,
            estimated_peak_memory_before_slicing=peak_before,
            estimated_peak_memory_after_slicing=peak_before,
        )
    if peak_before <= budget:
        return replace(
            plan,
            memory_budget_bytes=budget,
            estimated_peak_memory_before_slicing=peak_before,
            estimated_peak_memory_after_slicing=peak_before,
            slicing_reason="estimated peak already satisfies the memory budget",
        )

    eligible = tuple(
        sorted(
            index
            for index in network.indices
            if index not in network.open_indices
            and network.indices[index].dimension > 1
        )
    )
    selected: list[str] = []
    current_peak = peak_before
    remaining = set(eligible)
    while current_peak > budget and remaining:
        candidates = []
        for index in sorted(remaining):
            trial = frozenset((*selected, index))
            candidate_peak = _estimated_sliced_peak(
                network, plan, trial, constraints.precision_bytes
            )
            candidates.append((candidate_peak, index))
        best_peak, best_index = min(candidates)
        selected.append(best_index)
        remaining.remove(best_index)
        current_peak = best_peak

    if current_peak > budget:
        minimum_peak = _estimated_sliced_peak(
            network, plan, frozenset(eligible), constraints.precision_bytes
        )
        raise MemoryBudgetError(
            f"memory budget {budget} bytes is impossible for this plan: "
            f"peak before slicing is {peak_before} bytes and the smallest "
            f"supported exact-slicing peak is {minimum_peak} bytes using "
            f"indices {eligible}"
        )
    dimensions = tuple(
        (index, network.indices[index].dimension) for index in selected
    )
    return replace(
        plan,
        memory_budget_bytes=budget,
        estimated_peak_memory_before_slicing=peak_before,
        estimated_peak_memory_after_slicing=current_peak,
        slicing_indices=tuple(selected),
        slicing_dimensions=dimensions,
        slicing_reason=(
            "selected closed indices greedily by greatest estimated logical "
            "peak-memory reduction"
        ),
    )


def _greedy(network: TensorNetwork, constraints: PlanConstraints, mode: str) -> ContractionPlan:
    live = {name: node.indices for name, node in network.nodes.items()}
    steps: list[ContractionStep] = []
    peak = max((prod(network.indices[i].dimension for i in set(v)) for v in live.values()), default=1)
    while len(live) > 1:
        options = [
            _step(network, live, a, b, len(steps), constraints)
            for a, b in combinations(sorted(live), 2)
        ]
        feasible = [s for s in options if (constraints.max_intermediate_elements is None or s.output_elements <= constraints.max_intermediate_elements) and (constraints.max_memory_bytes is None or s.output_elements * constraints.precision_bytes <= constraints.max_memory_bytes)]
        if not feasible:
            raise MemoryError("no contraction satisfies the configured limits")
        if mode == "flops":
            chosen = min(feasible, key=lambda s: (s.flops, s.output_elements, s.left, s.right))
        elif mode == "memory":
            best_size = min(s.output_elements for s in feasible)
            size_ties = [s for s in feasible if s.output_elements == best_size]
            best_flops = min(s.flops for s in size_ties)
            # Deliberately take the reverse stable tie to diversify candidates
            # without weakening the memory-first objective.
            chosen = max((s for s in size_ties if s.flops == best_flops), key=lambda s: (s.left, s.right))
        elif mode == "energy":
            chosen = min(
                feasible,
                key=lambda s: (
                    float("inf") if s.estimated_energy_joules is None else s.estimated_energy_joules,
                    s.flops, s.output_elements, s.left, s.right,
                ),
            )
        else:
            chosen = min(feasible, key=lambda s: (s.flops * constraints.objective_flops_weight + s.output_elements * constraints.objective_memory_weight, s.left, s.right))
        del live[chosen.left], live[chosen.right]
        live[chosen.output] = chosen.output_indices
        steps.append(chosen)
        peak = max(peak, chosen.output_elements)
    flops = sum(s.flops for s in steps)
    score = constraints.objective_flops_weight * flops + constraints.objective_memory_weight * peak
    return _build_plan(mode, steps, peak, score, constraints.exact)


def _energy_beam(network, constraints):
    """Bounded lookahead for small networks. Greedy paths remain eligible."""
    live = {k: v.indices for k, v in network.nodes.items()}
    peak = max(_tensor_elements(network, inds, frozenset()) for inds in live.values())
    beam = [(0.0, peak, live, [])]
    for depth in range(len(live) - 1):
        choices = []
        for cost, peak, state, steps in beam:
            for a, b in combinations(sorted(state), 2):
                step = _step(network, state, a, b, depth, constraints)
                if (constraints.max_intermediate_elements and
                        step.output_elements > constraints.max_intermediate_elements):
                    continue
                if constraints.max_memory_bytes and step.output_elements * constraints.precision_bytes > constraints.max_memory_bytes:
                    continue
                updated = state.copy()
                del updated[a], updated[b]
                updated[step.output] = step.output_indices
                choices.append((cost + (step.flops if step.estimated_energy_joules is None else step.estimated_energy_joules),
                                max(peak, step.output_elements), updated, steps + [step]))
        beam = sorted(choices, key=lambda x: x[:2])[:constraints.beam_width]
    for i, (_, peak, _, steps) in enumerate(beam):
        score = (constraints.objective_flops_weight * sum(s.flops for s in steps)
                 + constraints.objective_memory_weight * peak)
        yield _build_plan(f"beam-{i}", steps, peak, score, constraints.exact)


def plan_contraction(network: TensorNetwork, constraints: PlanConstraints) -> PlanningResult:
    started = perf_counter()
    modes = (
        ("flops", "memory", "balanced", "energy")
        if constraints.energy_objective else ("flops", "memory", "balanced")
    )
    if constraints.energy_objective:
        if constraints.beam_width < 1:
            raise ValueError("beam_width must be positive")
        unique = {}
        failure = None
        for mode in modes:
            try:
                plan = _greedy(network, constraints, mode)
            except MemoryError as error:
                failure = error
                continue
            unique.setdefault(tuple((s.left, s.right) for s in plan.steps), plan)
        if 2 <= len(network.nodes) <= 8:
            for plan in _energy_beam(network, constraints):
                unique.setdefault(tuple((s.left, s.right) for s in plan.steps), plan)
        feasible = []
        for plan in unique.values():
            try:
                feasible.append(_apply_memory_policy(network, plan, constraints))
            except MemoryBudgetError as error:
                failure = error
        if not feasible:
            raise failure or MemoryError("no feasible contraction")
        # A sliced schedule repeats work outside the unsliced profile model.
        # Prefer directly modeled plans whenever available.
        selected = min(feasible, key=lambda p: (
            bool(p.slicing_indices),
            float("inf") if p.estimated_energy_joules is None else p.estimated_energy_joules,
            p.total_flops, p.peak_elements, p.name.startswith("beam-"), p.name))
        return PlanningResult(selected, tuple(feasible), perf_counter() - started)
    candidates = tuple(_greedy(network, constraints, mode) for mode in modes)
    selected_before_policy = min(
        candidates, key=lambda p: (p.score, p.total_flops, p.peak_elements, p.name),
    )
    selected = _apply_memory_policy(network, selected_before_policy, constraints)
    candidates = tuple(
        selected if candidate is selected_before_policy else candidate
        for candidate in candidates
    )
    return PlanningResult(selected, candidates, perf_counter() - started)


def build_ordered_plan(
    network: TensorNetwork,
    pairs: tuple[tuple[str, str], ...],
    name: str = "explicit",
    constraints: PlanConstraints | None = None,
) -> ContractionPlan:
    """Build and cost a user-specified pairwise order.

    Generated intermediates are named ``_t0``, ``_t1``, and so forth, making
    later pairs deterministic and serializable.
    """
    configured = constraints or PlanConstraints()
    live = {node_name: node.indices for node_name, node in network.nodes.items()}
    steps: list[ContractionStep] = []
    peak = max((prod(network.indices[i].dimension for i in set(v)) for v in live.values()), default=1)
    for number, (left, right) in enumerate(pairs):
        if left == right or left not in live or right not in live:
            raise ValueError(f"invalid explicit pair {(left, right)!r} at step {number}; live={sorted(live)}")
        step = _step(network, live, left, right, number, configured)
        if configured.max_intermediate_elements is not None and step.output_elements > configured.max_intermediate_elements:
            raise MemoryError(f"step {number} exceeds max_intermediate_elements")
        if configured.max_memory_bytes is not None and step.output_elements * configured.precision_bytes > configured.max_memory_bytes:
            raise MemoryError(f"step {number} exceeds max_memory_bytes")
        del live[left], live[right]
        live[step.output] = step.output_indices
        steps.append(step)
        peak = max(peak, step.output_elements)
    if len(live) != 1:
        raise ValueError(f"explicit order is incomplete; live={sorted(live)}")
    flops = sum(step.flops for step in steps)
    score = configured.objective_flops_weight * flops + configured.objective_memory_weight * peak
    plan = _build_plan(name, steps, peak, score, configured.exact)
    return _apply_memory_policy(network, plan, configured)
