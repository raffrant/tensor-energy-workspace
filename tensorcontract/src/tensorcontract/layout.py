"""Conservative layout planning for a three-factor batched matrix chain."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import prod
from typing import Mapping

from .planner import HardwareProfile
from .symbolics.ir import ContractionNode, SymbolicGraph


class LayoutPlanningError(ValueError):
    """Raised when a workload is outside the narrow Stage 12 family."""


class LayoutKind(str, Enum):
    """Physical layout classes represented by the Stage 12 planner."""

    CONTIGUOUS = "contiguous"
    STRIDED = "strided"


@dataclass(frozen=True, slots=True)
class TensorLayout:
    """Physical axis order and element strides for one tensor value."""

    kind: LayoutKind
    index_order: tuple[str, ...]
    shape: tuple[int, ...]
    strides: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.index_order or len(self.index_order) != len(self.shape):
            raise LayoutPlanningError("layout index order and shape must be nonempty and aligned")
        if len(self.strides) != len(self.shape):
            raise LayoutPlanningError("layout requires one stride per axis")
        if len(set(self.index_order)) != len(self.index_order):
            raise LayoutPlanningError("layout index order cannot repeat an index")
        if any(dimension < 1 for dimension in self.shape):
            raise LayoutPlanningError("layout dimensions must be positive")
        if any(stride < 0 for stride in self.strides):
            raise LayoutPlanningError("negative strides are outside the Stage 12 scope")
        if self.kind is LayoutKind.CONTIGUOUS and self.strides != _contiguous_strides(
            self.shape
        ):
            raise LayoutPlanningError("contiguous layout has inconsistent element strides")

    @classmethod
    def contiguous(
        cls,
        index_order: tuple[str, ...],
        dimensions: Mapping[str, int],
    ) -> "TensorLayout":
        shape = tuple(dimensions[index] for index in index_order)
        return cls(LayoutKind.CONTIGUOUS, index_order, shape, _contiguous_strides(shape))


@dataclass(frozen=True, slots=True)
class LayoutRequirement:
    """Required physical order and layout class for the final result."""

    kind: LayoutKind
    index_order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LayoutBackendCapabilities:
    """Narrow, explicit backend capabilities used during enumeration."""

    backend: str
    supports_strided_contractions: bool
    supports_fused_output_permutation: bool


@dataclass(frozen=True, slots=True)
class LayoutDecision:
    """One inspectable physical-layout choice in a candidate plan."""

    operation: str
    action: str
    input_layouts: tuple[TensorLayout, ...]
    output_layout: TensorLayout
    estimated_transpose_bytes: int
    fused: bool
    reason: str


@dataclass(frozen=True, slots=True)
class LayoutPlanCandidate:
    """One contraction order combined with concrete layout actions."""

    candidate_id: str
    contraction_order: tuple[tuple[str, str], tuple[str, str]]
    decisions: tuple[LayoutDecision, ...]
    estimated_flops: int
    estimated_contraction_data_movement_bytes: int
    estimated_layout_transformation_bytes: int
    estimated_total_data_movement_bytes: int
    estimated_runtime_seconds: float | None
    contains_uncalibrated_strided_access: bool

    def explain(self) -> str:
        lines = [
            f"{self.candidate_id}: order={self.contraction_order}",
            f"  estimated FLOPs={self.estimated_flops}",
            "  estimated contraction movement="
            f"{self.estimated_contraction_data_movement_bytes} bytes",
            "  estimated layout transformation="
            f"{self.estimated_layout_transformation_bytes} bytes",
            f"  estimated total movement={self.estimated_total_data_movement_bytes} bytes",
            f"  estimated runtime={self.estimated_runtime_seconds}",
        ]
        for decision in self.decisions:
            lines.append(
                f"  {decision.operation}: {decision.action}; "
                f"output={decision.output_layout.kind.value}"
                f"{decision.output_layout.index_order}; "
                f"transpose_bytes={decision.estimated_transpose_bytes}; "
                f"{decision.reason}"
            )
        if self.contains_uncalibrated_strided_access:
            lines.append("  warning: strided-access runtime is uncalibrated")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class LayoutPlanReport:
    """All joint candidates plus the selected explainable plan."""

    backend: str
    operation_name: str
    required_output_layout: LayoutRequirement
    candidates: tuple[LayoutPlanCandidate, ...]
    selected: LayoutPlanCandidate
    selection_reason: str

    def explain(self) -> str:
        lines = [
            f"LayoutPlanReport(backend={self.backend!r}, operation={self.operation_name!r})",
            f"required output={self.required_output_layout.kind.value}"
            f"{self.required_output_layout.index_order}",
            self.selection_reason,
            "candidates:",
        ]
        lines.extend(
            f"  - {candidate.explain().replace(chr(10), chr(10) + '    ')}"
            for candidate in self.candidates
        )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class LayoutPlannerOptions:
    """Static policy for the narrow layout search."""

    precision_bytes: int = 4
    hardware: HardwareProfile | None = None

    def __post_init__(self) -> None:
        if self.precision_bytes < 1:
            raise LayoutPlanningError("precision_bytes must be positive")


def backend_layout_capabilities(backend: str) -> LayoutBackendCapabilities:
    """Return capabilities already implemented by repository backends."""
    if backend in ("numpy", "torch"):
        return LayoutBackendCapabilities(backend, True, True)
    if backend == "triton":
        return LayoutBackendCapabilities(backend, False, False)
    raise LayoutPlanningError(f"unknown backend {backend!r}")


def plan_batched_matrix_chain_layouts(
    graph: SymbolicGraph,
    operation_name: str,
    *,
    input_layouts: Mapping[str, TensorLayout],
    required_output_layout: LayoutRequirement,
    backend: str = "numpy",
    options: LayoutPlannerOptions | None = None,
) -> LayoutPlanReport:
    """Jointly enumerate order and layouts for ``bik,bkj,bjl->bil`` only."""
    selected_options = options or LayoutPlannerOptions()
    capabilities = backend_layout_capabilities(backend)
    operation = graph.operations.get(operation_name)
    if not isinstance(operation, ContractionNode) or len(operation.inputs) != 3:
        raise LayoutPlanningError("Stage 12 requires one three-input contraction")
    first, second, third = operation.inputs
    first_indices = graph.value_indices(first)
    second_indices = graph.value_indices(second)
    third_indices = graph.value_indices(third)
    if any(len(indices) != 3 for indices in (first_indices, second_indices, third_indices)):
        raise LayoutPlanningError("Stage 12 requires three rank-3 inputs")
    batch, left_free, left_contract = first_indices
    expected_second = (batch, left_contract, second_indices[2])
    middle = second_indices[2]
    expected_third = (batch, middle, third_indices[2])
    right_free = third_indices[2]
    if second_indices != expected_second or third_indices != expected_third:
        raise LayoutPlanningError("input signatures are not a canonical batched matrix chain")
    logical_output = (batch, left_free, right_free)
    if operation.output_indices != logical_output:
        raise LayoutPlanningError(
            f"logical output must be {logical_output!r}, got {operation.output_indices!r}"
        )
    if set(required_output_layout.index_order) != set(logical_output):
        raise LayoutPlanningError("required output order must permute the logical output indices")
    if required_output_layout.kind is not LayoutKind.CONTIGUOUS:
        raise LayoutPlanningError("Stage 12 currently requires a contiguous final output")
    if set(input_layouts) != set(operation.inputs):
        raise LayoutPlanningError("input layouts must cover exactly the three contraction inputs")
    for name in operation.inputs:
        layout = input_layouts[name]
        if layout.index_order != graph.value_indices(name):
            raise LayoutPlanningError(
                f"input {name!r} layout order must match its symbolic index order"
            )
        if layout.shape != graph.value_shape(name):
            raise LayoutPlanningError(f"input {name!r} layout shape is inconsistent")
        if (
            layout.kind is LayoutKind.STRIDED
            and not capabilities.supports_strided_contractions
        ):
            raise LayoutPlanningError(
                f"backend {backend!r} does not support strided contraction inputs"
            )

    dimensions = {name: index.dimension for name, index in graph.indices.items()}
    itemsize = selected_options.precision_bytes
    output_layout = TensorLayout.contiguous(required_output_layout.index_order, dimensions)
    output_bytes = prod(output_layout.shape) * itemsize
    orders = (
        (
            "left-first",
            ((first, second), ("intermediate", third)),
            (batch, left_free, middle),
            graph.indices[batch].dimension
            * graph.indices[left_free].dimension
            * graph.indices[left_contract].dimension
            * graph.indices[middle].dimension
            + graph.indices[batch].dimension
            * graph.indices[left_free].dimension
            * graph.indices[middle].dimension
            * graph.indices[right_free].dimension,
        ),
        (
            "right-first",
            ((second, third), (first, "intermediate")),
            (batch, left_contract, right_free),
            graph.indices[batch].dimension
            * graph.indices[left_contract].dimension
            * graph.indices[middle].dimension
            * graph.indices[right_free].dimension
            + graph.indices[batch].dimension
            * graph.indices[left_free].dimension
            * graph.indices[left_contract].dimension
            * graph.indices[right_free].dimension,
        ),
    )
    final_actions: list[str]
    if required_output_layout.index_order == logical_output:
        final_actions = ["preserve-output"]
    else:
        final_actions = ["materialize-output"]
        if capabilities.supports_fused_output_permutation:
            final_actions.append("fuse-output-permutation")
    intermediate_actions = ["preserve-intermediate", "materialize-intermediate-transpose"]
    if capabilities.supports_strided_contractions:
        intermediate_actions.append("change-next-access-order")

    candidates: list[LayoutPlanCandidate] = []
    for order_name, contraction_order, native_intermediate_order, flops in orders:
        intermediate_elements = prod(dimensions[index] for index in native_intermediate_order)
        intermediate_bytes = intermediate_elements * itemsize
        input_bytes = {
            name: prod(graph.value_shape(name)) * itemsize for name in operation.inputs
        }
        contraction_movement = (
            sum(input_bytes.values()) + 2 * intermediate_bytes + output_bytes
        )
        permuted_intermediate = (
            native_intermediate_order[0],
            native_intermediate_order[2],
            native_intermediate_order[1],
        )
        native_layout = TensorLayout.contiguous(native_intermediate_order, dimensions)
        permuted_contiguous = TensorLayout.contiguous(permuted_intermediate, dimensions)
        permuted_strided = _permuted_view_layout(native_layout, permuted_intermediate)

        for intermediate_action in intermediate_actions:
            if intermediate_action == "preserve-intermediate":
                intermediate_layout = native_layout
                intermediate_layout_bytes = 0
                intermediate_reason = (
                    "preserve the producer's contiguous layout across the adjacent contraction"
                )
                strided = False
            elif intermediate_action == "materialize-intermediate-transpose":
                intermediate_layout = permuted_contiguous
                intermediate_layout_bytes = 2 * intermediate_bytes
                intermediate_reason = "materialize a contiguous transpose before the consumer"
                strided = False
            else:
                intermediate_layout = permuted_strided
                intermediate_layout_bytes = 0
                intermediate_reason = (
                    "change the consumer's access/index order and keep a zero-copy strided view"
                )
                strided = True
            intermediate_decision = LayoutDecision(
                operation=f"{operation_name}:intermediate",
                action=intermediate_action,
                input_layouts=(
                    input_layouts[contraction_order[0][0]],
                    input_layouts[contraction_order[0][1]],
                ),
                output_layout=intermediate_layout,
                estimated_transpose_bytes=intermediate_layout_bytes,
                fused=False,
                reason=intermediate_reason,
            )

            for final_action in final_actions:
                if final_action == "materialize-output":
                    final_layout_bytes = 0
                    if required_output_layout.index_order != logical_output:
                        final_layout_bytes = 2 * output_bytes
                    final_reason = (
                        "materialize the required output permutation"
                        if final_layout_bytes
                        else "the native output already satisfies the required layout"
                    )
                    fused = False
                elif final_action == "fuse-output-permutation":
                    final_layout_bytes = 0
                    final_reason = (
                        f"backend {backend!r} can emit the required output index order directly"
                    )
                    fused = True
                else:
                    final_layout_bytes = 0
                    final_reason = "preserve the native contiguous output layout"
                    fused = False
                final_decision = LayoutDecision(
                    operation=f"{operation_name}:output",
                    action=final_action,
                    input_layouts=tuple(
                        intermediate_layout if name == "intermediate" else input_layouts[name]
                        for name in contraction_order[1]
                    ),
                    output_layout=output_layout,
                    estimated_transpose_bytes=final_layout_bytes,
                    fused=fused,
                    reason=final_reason,
                )
                layout_bytes = intermediate_layout_bytes + final_layout_bytes
                total_movement = contraction_movement + layout_bytes
                runtime = _estimated_runtime(
                    selected_options.hardware,
                    flops,
                    contraction_movement,
                    layout_bytes,
                    int(intermediate_layout_bytes > 0) + int(final_layout_bytes > 0),
                )
                candidate_id = f"{order_name}/{intermediate_action}/{final_action}"
                candidates.append(LayoutPlanCandidate(
                    candidate_id,
                    contraction_order,
                    (intermediate_decision, final_decision),
                    flops,
                    contraction_movement,
                    layout_bytes,
                    total_movement,
                    runtime,
                    strided,
                ))

    def rank(candidate: LayoutPlanCandidate) -> tuple[float | int, ...]:
        strided_penalty = int(candidate.contains_uncalibrated_strided_access)
        if candidate.estimated_runtime_seconds is not None:
            return (
                strided_penalty,
                candidate.estimated_runtime_seconds,
                candidate.estimated_total_data_movement_bytes,
                candidate.estimated_flops,
                candidate.candidate_id,
            )
        return (
            strided_penalty,
            candidate.estimated_flops,
            candidate.estimated_total_data_movement_bytes,
            candidate.estimated_layout_transformation_bytes,
            candidate.candidate_id,
        )

    selected = min(candidates, key=rank)
    mode = (
        "modeled runtime"
        if selected.estimated_runtime_seconds is not None
        else "FLOPs then bytes"
    )
    reason = (
        f"selected {selected.candidate_id!r} by conservative {mode} ranking; "
        "uncalibrated strided access is ranked after contiguous alternatives. "
        "All byte and runtime values are estimates, not measurements."
    )
    return LayoutPlanReport(
        backend,
        operation_name,
        required_output_layout,
        tuple(candidates),
        selected,
        reason,
    )


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride = 1
    result: list[int] = []
    for dimension in reversed(shape):
        result.append(stride)
        stride *= dimension
    return tuple(reversed(result))


def _permuted_view_layout(
    source: TensorLayout,
    order: tuple[str, ...],
) -> TensorLayout:
    if set(order) != set(source.index_order):
        raise LayoutPlanningError("view order must permute source indices")
    axes = tuple(source.index_order.index(index) for index in order)
    return TensorLayout(
        LayoutKind.STRIDED,
        order,
        tuple(source.shape[axis] for axis in axes),
        tuple(source.strides[axis] for axis in axes),
    )


def _estimated_runtime(
    hardware: HardwareProfile | None,
    flops: int,
    contraction_bytes: int,
    layout_bytes: int,
    layout_kernel_count: int,
) -> float | None:
    if hardware is None:
        return None
    layout_bandwidth = hardware.layout_bandwidth_bytes_s or hardware.bandwidth_bytes_s
    return (
        flops / hardware.peak_flops_s
        + contraction_bytes / hardware.bandwidth_bytes_s
        + layout_bytes / layout_bandwidth
        + (2 + layout_kernel_count) * hardware.kernel_launch_overhead_s
    )


__all__ = [
    "LayoutBackendCapabilities",
    "LayoutDecision",
    "LayoutKind",
    "LayoutPlanCandidate",
    "LayoutPlanReport",
    "LayoutPlannerOptions",
    "LayoutPlanningError",
    "LayoutRequirement",
    "TensorLayout",
    "backend_layout_capabilities",
    "plan_batched_matrix_chain_layouts",
]
