"""Deterministic, analysis-only tensor lifetime and reuse reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


TensorLifetimeKind = Literal["input", "intermediate", "output"]


class LivenessAnalysisError(ValueError):
    """Raised when a plan does not contain enough information for analysis."""


@dataclass(frozen=True, slots=True)
class TensorLifetime:
    """Inclusive logical lifetime for one tensor value."""

    name: str
    bytes: int
    created_at: int
    last_use: int
    kind: TensorLifetimeKind

    def __post_init__(self) -> None:
        if not self.name or self.bytes < 0:
            raise LivenessAnalysisError("tensor lifetimes require a name and nonnegative size")
        if self.created_at < -1 or self.last_use < self.created_at:
            raise LivenessAnalysisError("tensor lifetime interval is invalid")

    @property
    def lifetime(self) -> tuple[int, int]:
        return (self.created_at, self.last_use)


@dataclass(frozen=True, slots=True)
class BufferReuseOpportunity:
    """A legal capacity-compatible reuse pair, not an allocation decision."""

    released_tensor: str
    reusable_by: str
    available_after_step: int
    capacity_bytes: int
    required_bytes: int


@dataclass(frozen=True, slots=True)
class LivenessReport:
    """Tensor lifetimes, logical peak memory, and legal reuse candidates."""

    plan_type: str
    lifetimes: tuple[TensorLifetime, ...]
    estimated_peak_live_memory_bytes: int
    peak_step: int | None
    reuse_opportunities: tuple[BufferReuseOpportunity, ...]
    step_indexing: str = "zero-based; -1 denotes values live before step 0"

    @property
    def intermediates(self) -> tuple[TensorLifetime, ...]:
        """Return operation-created values in deterministic creation order."""
        return tuple(item for item in self.lifetimes if item.kind != "input")

    def report(self) -> str:
        """Return a readable table without changing or executing the plan."""
        rows = [
            "intermediate   bytes   created_at   last_use   lifetime",
            "------------   -----   ----------   --------   --------",
        ]
        rows.extend(
            f"{item.name:<14} {item.bytes:>5}   {item.created_at:>10}   "
            f"{item.last_use:>8}   [{item.created_at}, {item.last_use}]"
            for item in self.intermediates
        )
        rows.append(
            f"estimated peak live memory: {self.estimated_peak_live_memory_bytes} bytes "
            f"at step {self.peak_step}"
        )
        if self.reuse_opportunities:
            rows.append("legal buffer reuse opportunities:")
            rows.extend(
                f"  {item.released_tensor} -> {item.reusable_by} "
                f"after step {item.available_after_step} "
                f"({item.capacity_bytes} >= {item.required_bytes} bytes)"
                for item in self.reuse_opportunities
            )
        else:
            rows.append("legal buffer reuse opportunities: none")
        rows.append("analysis only: no buffers were allocated or reused")
        return "\n".join(rows)


def _reuse_opportunities(
    lifetimes: tuple[TensorLifetime, ...],
) -> tuple[BufferReuseOpportunity, ...]:
    released = tuple(item for item in lifetimes if item.kind == "intermediate")
    created = tuple(item for item in lifetimes if item.kind != "input")
    opportunities = [
        BufferReuseOpportunity(
            released_tensor=source.name,
            reusable_by=target.name,
            available_after_step=source.last_use,
            capacity_bytes=source.bytes,
            required_bytes=target.bytes,
        )
        for source in released
        for target in created
        if source.last_use < target.created_at and source.bytes >= target.bytes
    ]
    return tuple(
        sorted(
            opportunities,
            key=lambda item: (
                item.available_after_step,
                item.reusable_by,
                item.released_tensor,
            ),
        )
    )


def _analyze_symbolic(plan: Any) -> LivenessReport:
    steps = tuple(plan.steps)
    step_count = len(steps)
    step_by_name = {step.name: position for position, step in enumerate(steps)}
    last_uses: dict[str, int] = {}
    for position, step in enumerate(steps):
        for dependency in step.dependencies:
            last_uses[dependency] = position

    lifetimes: list[TensorLifetime] = []
    for name in plan.graph.tensors:
        last_use = last_uses.get(name, step_count)
        elements = 1
        for dimension in plan.graph.value_shape(name):
            elements *= dimension
        lifetimes.append(
            TensorLifetime(name, elements * plan.precision_bytes, -1, last_use, "input")
        )
    outputs = set(plan.graph.output_names)
    for step in steps:
        creation = step_by_name[step.name]
        retained = step.name in outputs
        lifetimes.append(
            TensorLifetime(
                step.name,
                step.estimated_output_bytes_written,
                creation,
                step_count if retained else last_uses[step.name],
                "output" if retained else "intermediate",
            )
        )

    ordered = tuple(lifetimes)
    peak_bytes = 0
    peak_step: int | None = None
    for position in range(-1, step_count):
        live_bytes = sum(
            item.bytes
            for item in ordered
            if item.created_at <= position <= item.last_use
        )
        if live_bytes > peak_bytes:
            peak_bytes = live_bytes
            peak_step = position
    if peak_bytes != plan.cost.peak_memory_bytes:
        raise LivenessAnalysisError(
            "symbolic liveness peak is inconsistent with the plan cost model: "
            f"{peak_bytes} != {plan.cost.peak_memory_bytes}"
        )
    return LivenessReport(
        "SymbolicExecutionPlan",
        ordered,
        peak_bytes,
        peak_step,
        _reuse_opportunities(ordered),
    )


def _analyze_concrete(plan: Any) -> LivenessReport:
    steps = tuple(plan.steps)
    step_count = len(steps)
    produced = {step.output for step in steps}
    last_uses: dict[str, int] = {}
    for position, step in enumerate(steps):
        for dependency in (step.left, step.right):
            if dependency in produced:
                last_uses[dependency] = position

    lifetimes: list[TensorLifetime] = []
    for position, step in enumerate(steps):
        retained = step.output not in last_uses
        lifetimes.append(
            TensorLifetime(
                step.output,
                step.estimated_output_bytes_written,
                position,
                step_count if retained else last_uses[step.output],
                "output" if retained else "intermediate",
            )
        )
    ordered = tuple(lifetimes)
    if steps:
        peak_step, peak_bytes = max(
            enumerate(step.estimated_peak_live_memory_bytes for step in steps),
            key=lambda item: (item[1], -item[0]),
        )
    else:
        peak_step, peak_bytes = None, 0
    if peak_bytes != plan.estimated_peak_live_memory_bytes:
        raise LivenessAnalysisError(
            "concrete liveness peak is inconsistent with the plan cost model: "
            f"{peak_bytes} != {plan.estimated_peak_live_memory_bytes}"
        )
    return LivenessReport(
        "ContractionPlan",
        ordered,
        peak_bytes,
        peak_step,
        _reuse_opportunities(ordered),
    )


def analyze_plan_liveness(plan: Any) -> LivenessReport:
    """Analyze either current plan representation without executing it."""
    if hasattr(plan, "graph") and hasattr(plan, "cost"):
        return _analyze_symbolic(plan)
    if hasattr(plan, "steps") and hasattr(plan, "estimated_peak_live_memory_bytes"):
        return _analyze_concrete(plan)
    raise TypeError(
        "liveness analysis supports SymbolicExecutionPlan and ContractionPlan"
    )


__all__ = [
    "BufferReuseOpportunity",
    "LivenessAnalysisError",
    "LivenessReport",
    "TensorLifetime",
    "analyze_plan_liveness",
]
