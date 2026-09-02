"""Deterministic contraction planning for the fixed-shape symbolic IR."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from math import prod

from ..device_profile import DeviceCalibrationProfile
from ..numerics import NumericalPolicy
from ..planner import HardwareProfile
from .errors import SymbolicValidationError
from .ir import (
    ContractionNode, ElementwiseNode, OperationNode, ReductionNode,
    SymbolicGraph, TransposeNode,
)


class SymbolicPlanningError(ValueError):
    """Base class for symbolic planning failures."""


class InvalidSymbolicGraphError(SymbolicPlanningError):
    """Raised when planning is requested for an invalid symbolic graph."""


class PlanningUnavailableError(SymbolicPlanningError):
    """Raised when a requested planning strategy is unavailable."""


@dataclass(frozen=True, slots=True)
class SymbolicPlannerOptions:
    """Configuration for deterministic symbolic contraction planning."""

    strategy: str = "greedy"
    precision_bytes: int = 8
    max_intermediate_elements: int | None = None
    allow_fallback: bool = True
    device_profile: HardwareProfile | DeviceCalibrationProfile | None = None
    input_device: str | None = None
    output_device: str | None = None
    numerical_policy: NumericalPolicy | None = None

    def __post_init__(self) -> None:
        if self.precision_bytes < 1:
            raise SymbolicPlanningError("precision_bytes must be positive")
        if self.max_intermediate_elements is not None and self.max_intermediate_elements < 1:
            raise SymbolicPlanningError("max_intermediate_elements must be positive")
        if self.input_device == "" or self.output_device == "":
            raise SymbolicPlanningError("configured input/output devices cannot be empty")
        if self.numerical_policy is not None and self.numerical_policy.storage_bytes != (
            self.precision_bytes
        ):
            raise SymbolicPlanningError(
                f"numerical-policy storage requires {self.numerical_policy.storage_bytes} "
                f"bytes but precision_bytes is {self.precision_bytes}"
            )


@dataclass(frozen=True, slots=True)
class SymbolicPlanStep:
    """One executable operation and its static cost estimates."""

    name: str
    source_operation: str
    operation_type: str
    dependencies: tuple[str, ...]
    output_indices: tuple[str, ...]
    output_shape: tuple[int, ...]
    estimated_flops: int
    output_elements: int
    materialized_elements: int
    estimated_input_bytes_read: int
    estimated_output_bytes_written: int
    estimated_temporary_bytes: int
    arithmetic_intensity: float
    estimated_peak_live_memory_bytes: int
    estimated_kernel_count: int
    estimated_host_device_transfer_bytes: int | None
    estimated_layout_transformation_bytes: int
    estimated_layout_transformation_seconds: float | None
    estimated_runtime_seconds: float | None
    runtime_prediction_source: str | None
    calibration_record_id: str | None

    def __str__(self) -> str:
        return (
            f"{self.name}: {self.operation_type}({', '.join(self.dependencies)}) "
            f"-> {self.output_indices} shape={self.output_shape} "
            f"estimated_flops={self.estimated_flops} "
            f"read_bytes={self.estimated_input_bytes_read} "
            f"write_bytes={self.estimated_output_bytes_written} "
            f"temporary_bytes={self.estimated_temporary_bytes} "
            f"arithmetic_intensity={self.arithmetic_intensity:.6g} "
            f"peak_live_bytes={self.estimated_peak_live_memory_bytes} "
            f"kernels={self.estimated_kernel_count} "
            f"host_device_bytes={self.estimated_host_device_transfer_bytes} "
            f"layout_bytes={self.estimated_layout_transformation_bytes} "
            f"layout_seconds={self.estimated_layout_transformation_seconds} "
            f"runtime_prediction={self.runtime_prediction_source} "
            f"estimated_runtime_seconds={self.estimated_runtime_seconds}"
        )


@dataclass(frozen=True, slots=True)
class SymbolicPlanCost:
    """Aggregate cost estimates for a symbolic execution plan."""

    total_flops: int
    peak_live_elements: int
    peak_memory_bytes: int
    total_materialized_elements: int
    temporary_materialization_elements: int
    total_input_bytes_read: int
    total_output_bytes_written: int
    total_temporary_bytes: int
    arithmetic_intensity: float
    kernel_count: int
    total_host_device_transfer_bytes: int | None
    total_layout_transformation_bytes: int
    estimated_layout_transformation_seconds: float | None
    estimated_runtime_seconds: float | None
    runtime_prediction_source: str | None


@dataclass(frozen=True)
class SymbolicExecutionPlan:
    """A validated pairwise execution graph with explainable static costs."""

    graph: SymbolicGraph
    steps: tuple[SymbolicPlanStep, ...]
    cost: SymbolicPlanCost
    strategy: str
    precision_bytes: int
    max_intermediate_elements: int | None = None
    device_profile: HardwareProfile | DeviceCalibrationProfile | None = None
    input_device: str | None = None
    output_device: str | None = None
    numerical_policy: NumericalPolicy | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        """Check graph, step, and aggregate-cost consistency."""
        try:
            self.graph.validate()
        except SymbolicValidationError as error:
            raise InvalidSymbolicGraphError(f"planned graph is invalid: {error}") from error
        operation_names = tuple(self.graph.operations)
        step_names = tuple(step.name for step in self.steps)
        if operation_names != step_names:
            raise SymbolicPlanningError(
                f"plan steps {step_names} do not match graph operations {operation_names}"
            )
        for step in self.steps:
            if step.output_shape != self.graph.value_shape(step.name):
                raise SymbolicPlanningError(f"step {step.name!r} has an inconsistent output shape")
            if step.output_elements != max(1, prod(step.output_shape)):
                raise SymbolicPlanningError(f"step {step.name!r} has an inconsistent output size")
            operation = self.graph.operations[step.name]
            if step.estimated_flops != _operation_flops(self.graph, operation):
                raise SymbolicPlanningError(
                    f"step {step.name!r} has an inconsistent FLOP estimate"
                )
            if step.materialized_elements != step.output_elements:
                raise SymbolicPlanningError(
                    f"step {step.name!r} has an inconsistent materialization estimate"
                )
            if isinstance(operation, ContractionNode) and len(operation.inputs) != 2:
                raise SymbolicPlanningError(f"planned contraction {step.name!r} is not pairwise")
        if self.cost.total_flops != sum(step.estimated_flops for step in self.steps):
            raise SymbolicPlanningError("aggregate FLOP estimate is inconsistent")
        if self.cost.total_materialized_elements != sum(
            step.materialized_elements for step in self.steps
        ):
            raise SymbolicPlanningError("aggregate materialization estimate is inconsistent")
        if self.cost.peak_memory_bytes != self.cost.peak_live_elements * self.precision_bytes:
            raise SymbolicPlanningError("peak byte estimate is inconsistent with precision")
        expected_steps, expected_cost = _build_steps_and_cost(
            self.graph,
            {step.name: step.source_operation for step in self.steps},
            SymbolicPlannerOptions(
                strategy=self.strategy,
                precision_bytes=self.precision_bytes,
                max_intermediate_elements=self.max_intermediate_elements,
                device_profile=self.device_profile,
                input_device=self.input_device,
                output_device=self.output_device,
                numerical_policy=self.numerical_policy,
            ),
        )
        if self.steps != expected_steps:
            raise SymbolicPlanningError("per-step analytical cost report is inconsistent")
        if self.cost.peak_live_elements != expected_cost.peak_live_elements:
            raise SymbolicPlanningError("peak live-memory estimate is inconsistent")
        if (
            self.cost.temporary_materialization_elements
            != expected_cost.temporary_materialization_elements
        ):
            raise SymbolicPlanningError("temporary materialization estimate is inconsistent")
        if self.cost != expected_cost:
            raise SymbolicPlanningError("aggregate analytical cost report is inconsistent")

    def debug_string(self) -> str:
        """Return a stable multiline explanation of the selected plan."""
        lines = [
            f"SymbolicExecutionPlan(strategy={self.strategy!r}, "
            f"fallback_used={self.fallback_used}, steps={len(self.steps)})"
        ]
        lines.extend(f"  {number:02d}. {step}" for number, step in enumerate(self.steps, 1))
        lines.append(
            "  cost: "
            f"flops={self.cost.total_flops}, peak_elements={self.cost.peak_live_elements}, "
            f"peak_bytes={self.cost.peak_memory_bytes}, "
            f"materialized={self.cost.total_materialized_elements}, "
            f"temporary={self.cost.temporary_materialization_elements}, "
            f"read_bytes={self.cost.total_input_bytes_read}, "
            f"write_bytes={self.cost.total_output_bytes_written}, "
            f"temporary_bytes={self.cost.total_temporary_bytes}, "
            f"arithmetic_intensity={self.cost.arithmetic_intensity:.6g}, "
            f"kernels={self.cost.kernel_count}, "
            f"host_device_bytes={self.cost.total_host_device_transfer_bytes}, "
            f"layout_bytes={self.cost.total_layout_transformation_bytes}, "
            f"layout_seconds={self.cost.estimated_layout_transformation_seconds}, "
            f"runtime_prediction={self.cost.runtime_prediction_source}, "
            f"estimated_runtime_seconds={self.cost.estimated_runtime_seconds}"
        )
        if self.numerical_policy is not None:
            lines.append(
                "  numerical_policy: "
                f"storage={self.numerical_policy.storage_dtype}, "
                f"accumulation={self.numerical_policy.accumulation_dtype}, "
                f"maximum_relative_error={self.numerical_policy.maximum_relative_error}, "
                f"deterministic={self.numerical_policy.deterministic}, "
                f"TF32_allowed={self.numerical_policy.allow_tf32}"
            )
        if self.fallback_reason is not None:
            lines.append(f"  fallback_reason: {self.fallback_reason}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.debug_string()


def _elements(graph: SymbolicGraph, indices: tuple[str, ...]) -> int:
    return max(1, prod(graph.indices[index].dimension for index in indices))


def _pair_output_indices(
    left: tuple[str, ...],
    right: tuple[str, ...],
    other_signatures: tuple[tuple[str, ...], ...],
    final_output: tuple[str, ...],
) -> tuple[str, ...]:
    required = set(final_output)
    for signature in other_signatures:
        required.update(signature)
    union = tuple(dict.fromkeys(left + right))
    return tuple(index for index in union if index in required)


def _unique_intermediate_name(operation_name: str, number: int, reserved: set[str]) -> str:
    stem = f"__plan_{operation_name}_{number}"
    candidate = stem
    suffix = 0
    while candidate in reserved:
        suffix += 1
        candidate = f"{stem}_{suffix}"
    reserved.add(candidate)
    return candidate


def _lower_contraction(
    target: SymbolicGraph,
    operation: ContractionNode,
    strategy: str,
    options: SymbolicPlannerOptions,
    reserved: set[str],
) -> dict[str, str]:
    live = {name: target.value_indices(name) for name in operation.inputs}
    sources: dict[str, str] = {}
    previous: str | None = None
    number = 0
    while len(live) > 1:
        keys = tuple(live)
        if strategy == "greedy":
            candidates: list[tuple[int, int, str, str, tuple[str, ...]]] = []
            for left, right in combinations(keys, 2):
                others = tuple(
                    signature for name, signature in live.items()
                    if name not in (left, right)
                )
                output = _pair_output_indices(
                    live[left], live[right], others, operation.output_indices
                )
                output_elements = _elements(target, output)
                union = tuple(dict.fromkeys(live[left] + live[right]))
                flops = _elements(target, union)
                if options.max_intermediate_elements is None or output_elements <= options.max_intermediate_elements:
                    candidates.append((output_elements, flops, left, right, output))
            if not candidates:
                raise SymbolicPlanningError(
                    f"contraction {operation.name!r} has no pair satisfying max_intermediate_elements"
                )
            _, _, left, right, output_indices = min(candidates)
        else:
            if previous is None:
                left, right = keys[0], keys[1]
            else:
                left = previous
                right = next(name for name in keys if name != previous)
            others = tuple(
                signature for name, signature in live.items()
                if name not in (left, right)
            )
            output_indices = _pair_output_indices(
                live[left], live[right], others, operation.output_indices
            )
            if (
                options.max_intermediate_elements is not None
                and _elements(target, output_indices) > options.max_intermediate_elements
            ):
                raise SymbolicPlanningError(
                    f"contraction {operation.name!r} exceeds max_intermediate_elements"
                )

        output_name = (
            operation.name
            if len(live) == 2
            else _unique_intermediate_name(operation.name, number, reserved)
        )
        pair = ContractionNode(
            output_name,
            (left, right),
            operation.output_indices if len(live) == 2 else output_indices,
            {**operation.metadata, "planned_from": operation.name},
        )
        target.add_operation(pair)
        sources[output_name] = operation.name
        del live[left], live[right]
        live[output_name] = pair.output_indices
        previous = output_name
        number += 1
    return sources


def _operation_flops(graph: SymbolicGraph, operation: OperationNode) -> int:
    if isinstance(operation, ContractionNode):
        union = tuple(
            dict.fromkeys(
                index for dependency in operation.inputs
                for index in graph.value_indices(dependency)
            )
        )
        return _elements(graph, union)
    if isinstance(operation, ElementwiseNode):
        return _elements(graph, operation.output_indices) * max(0, len(operation.inputs) - 1)
    if isinstance(operation, ReductionNode):
        return _elements(graph, graph.value_indices(operation.input))
    if isinstance(operation, TransposeNode):
        return 0
    raise SymbolicPlanningError(f"cannot cost operation {operation!r}")


def _estimate_runtime(
    profile: HardwareProfile | DeviceCalibrationProfile | None,
    *,
    flops: int,
    input_bytes: int,
    output_bytes: int,
    layout_bytes: int,
    transfer_bytes: int | None,
    kernel_count: int,
    calibrated_latency_seconds: float | None,
) -> tuple[float | None, float | None, str | None]:
    """Return runtime, layout time, and prediction provenance."""
    if profile is None:
        return None, None, None
    compute_seconds = flops / profile.peak_flops_s
    memory_seconds = (
        input_bytes + output_bytes
    ) / profile.bandwidth_bytes_s
    layout_bandwidth = (
        profile.layout_bandwidth_bytes_s
        or profile.bandwidth_bytes_s
    )
    layout_seconds = layout_bytes / layout_bandwidth
    if transfer_bytes is None:
        return None, layout_seconds, None
    if transfer_bytes:
        if profile.host_device_bandwidth_bytes_s is None:
            source = "calibrated-transfer-unknown" if calibrated_latency_seconds else "analytical-transfer-unknown"
            return None, layout_seconds, source
        transfer_seconds = transfer_bytes / profile.host_device_bandwidth_bytes_s
    else:
        transfer_seconds = 0.0
    if calibrated_latency_seconds is not None:
        return calibrated_latency_seconds + transfer_seconds, layout_seconds, "calibrated"
    runtime = (
        max(compute_seconds, memory_seconds, layout_seconds)
        + transfer_seconds
        + kernel_count * profile.kernel_launch_overhead_s
    )
    source = (
        "analytical-fallback"
        if isinstance(profile, DeviceCalibrationProfile)
        else "analytical"
    )
    return runtime, layout_seconds, source


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride = 1
    result: list[int] = []
    for dimension in reversed(shape):
        result.append(stride)
        stride *= dimension
    return tuple(reversed(result))


def _calibration_match(
    profile: HardwareProfile | DeviceCalibrationProfile | None,
    graph: SymbolicGraph,
    operation: OperationNode,
    precision_bytes: int,
) -> tuple[float | None, str | None]:
    if not isinstance(profile, DeviceCalibrationProfile):
        return None, None
    values = (*operation.dependencies, operation.name)
    metadata = tuple(
        (
            graph.tensors[name].metadata
            if name in graph.tensors
            else graph.operations[name].metadata
        )
        for name in values
    )
    if any(item.get("layout") != "c-contiguous" for item in metadata):
        return None, None
    dtype = {2: "float16", 4: "float32", 8: "float64"}.get(
        precision_bytes, f"bytes{precision_bytes}"
    )
    shapes = tuple(
        graph.value_shape(dependency) for dependency in operation.dependencies
    ) + (graph.value_shape(operation.name),)
    strides = tuple(_contiguous_strides(shape) for shape in shapes)
    family = (
        "contraction"
        if isinstance(operation, ContractionNode)
        else type(operation).__name__.removesuffix("Node").lower()
    )
    record = profile.find_record(
        operation_family=family,
        dtype=dtype,
        shapes=shapes,
        strides=strides,
    )
    if record is None:
        return None, None
    return record.measured_latency_seconds, record.record_id


def _build_steps_and_cost(
    graph: SymbolicGraph,
    sources: dict[str, str],
    options: SymbolicPlannerOptions,
) -> tuple[tuple[SymbolicPlanStep, ...], SymbolicPlanCost]:
    precision_bytes = options.precision_bytes
    steps: list[SymbolicPlanStep] = []
    sizes = {name: _elements(graph, tensor.indices) for name, tensor in graph.tensors.items()}
    remaining = Counter(
        dependency for operation in graph.operations.values()
        for dependency in operation.dependencies
    )
    final_outputs = set(graph.output_names)
    live_elements = sum(sizes[name] for name in graph.tensors)
    peak_elements = live_elements
    transferred_inputs: set[str] = set()
    for operation in graph.operations.values():
        name = operation.name
        shape = graph.value_shape(name)
        output_elements = max(1, prod(shape))
        sizes[name] = output_elements
        input_elements = sum(sizes[dependency] for dependency in operation.dependencies)
        input_bytes = input_elements * precision_bytes
        output_bytes = output_elements * precision_bytes
        temporary_bytes = 0 if name in final_outputs else output_bytes
        layout_bytes = (
            input_bytes + output_bytes if isinstance(operation, TransposeNode) else 0
        )
        kernel_count = 1

        transfer_bytes: int | None = None
        profile = options.device_profile
        if profile is not None:
            transfer_bytes = 0
            source_device = options.input_device or profile.device
            for dependency in operation.dependencies:
                if (
                    dependency in graph.tensors
                    and dependency not in transferred_inputs
                    and source_device != profile.device
                ):
                    transfer_bytes += sizes[dependency] * precision_bytes
                    transferred_inputs.add(dependency)
            destination = options.output_device or profile.device
            if name in final_outputs and destination != profile.device:
                transfer_bytes += output_bytes

        flops = _operation_flops(graph, operation)
        calibrated_latency, calibration_record_id = _calibration_match(
            profile, graph, operation, precision_bytes
        )
        runtime, layout_seconds, prediction_source = _estimate_runtime(
            profile,
            flops=flops,
            input_bytes=input_bytes,
            output_bytes=output_bytes,
            layout_bytes=layout_bytes,
            transfer_bytes=transfer_bytes,
            kernel_count=kernel_count,
            calibrated_latency_seconds=calibrated_latency,
        )
        live_elements += output_elements
        peak_elements = max(peak_elements, live_elements)
        traffic_bytes = input_bytes + output_bytes
        steps.append(
            SymbolicPlanStep(
                name=name,
                source_operation=sources.get(name, name),
                operation_type=type(operation).__name__,
                dependencies=operation.dependencies,
                output_indices=operation.output_indices,
                output_shape=shape,
                estimated_flops=flops,
                output_elements=output_elements,
                materialized_elements=output_elements,
                estimated_input_bytes_read=input_bytes,
                estimated_output_bytes_written=output_bytes,
                estimated_temporary_bytes=temporary_bytes,
                arithmetic_intensity=flops / traffic_bytes if traffic_bytes else 0.0,
                estimated_peak_live_memory_bytes=live_elements * precision_bytes,
                estimated_kernel_count=kernel_count,
                estimated_host_device_transfer_bytes=transfer_bytes,
                estimated_layout_transformation_bytes=layout_bytes,
                estimated_layout_transformation_seconds=layout_seconds,
                estimated_runtime_seconds=runtime,
                runtime_prediction_source=prediction_source,
                calibration_record_id=calibration_record_id,
            )
        )
        for dependency in operation.dependencies:
            remaining[dependency] -= 1
            if remaining[dependency] == 0 and dependency not in final_outputs:
                live_elements -= sizes[dependency]

    total_materialized = sum(step.materialized_elements for step in steps)
    temporary = sum(
        step.materialized_elements for step in steps if step.name not in final_outputs
    )
    total_input_bytes = sum(step.estimated_input_bytes_read for step in steps)
    total_output_bytes = sum(step.estimated_output_bytes_written for step in steps)
    total_traffic_bytes = total_input_bytes + total_output_bytes
    transfer_values = [step.estimated_host_device_transfer_bytes for step in steps]
    total_transfer_bytes = (
        None if options.device_profile is None or any(value is None for value in transfer_values)
        else sum(value or 0 for value in transfer_values)
    )
    layout_seconds_values = [
        step.estimated_layout_transformation_seconds for step in steps
    ]
    total_layout_seconds = (
        None if options.device_profile is None or any(value is None for value in layout_seconds_values)
        else sum(value or 0.0 for value in layout_seconds_values)
    )
    runtime_values = [step.estimated_runtime_seconds for step in steps]
    total_runtime = (
        None if options.device_profile is None or any(value is None for value in runtime_values)
        else sum(value or 0.0 for value in runtime_values)
    )
    prediction_sources = {
        step.runtime_prediction_source
        for step in steps
        if step.runtime_prediction_source is not None
    }
    if not prediction_sources:
        aggregate_prediction_source = None
    elif len(prediction_sources) == 1:
        aggregate_prediction_source = next(iter(prediction_sources))
    else:
        aggregate_prediction_source = "mixed-calibrated-and-analytical"
    cost = SymbolicPlanCost(
        total_flops=sum(step.estimated_flops for step in steps),
        peak_live_elements=peak_elements,
        peak_memory_bytes=peak_elements * precision_bytes,
        total_materialized_elements=total_materialized,
        temporary_materialization_elements=temporary,
        total_input_bytes_read=total_input_bytes,
        total_output_bytes_written=total_output_bytes,
        total_temporary_bytes=sum(step.estimated_temporary_bytes for step in steps),
        arithmetic_intensity=(
            sum(step.estimated_flops for step in steps) / total_traffic_bytes
            if total_traffic_bytes else 0.0
        ),
        kernel_count=sum(step.estimated_kernel_count for step in steps),
        total_host_device_transfer_bytes=total_transfer_bytes,
        total_layout_transformation_bytes=sum(
            step.estimated_layout_transformation_bytes for step in steps
        ),
        estimated_layout_transformation_seconds=total_layout_seconds,
        estimated_runtime_seconds=total_runtime,
        runtime_prediction_source=aggregate_prediction_source,
    )
    return tuple(steps), cost


def plan_symbolic_contractions(
    graph: SymbolicGraph,
    options: SymbolicPlannerOptions | None = None,
) -> SymbolicExecutionPlan:
    """Lower a valid symbolic graph to a deterministic pairwise plan."""
    configured = options or SymbolicPlannerOptions()
    try:
        graph.validate()
    except SymbolicValidationError as error:
        raise InvalidSymbolicGraphError(
            f"cannot plan invalid symbolic graph: {error}"
        ) from error

    fallback_used = False
    fallback_reason: str | None = None
    if configured.strategy in ("greedy", "input-order"):
        strategy = configured.strategy
    elif configured.allow_fallback:
        strategy = "input-order"
        fallback_used = True
        fallback_reason = f"strategy {configured.strategy!r} is unavailable"
    else:
        raise PlanningUnavailableError(
            f"planning strategy {configured.strategy!r} is unavailable"
        )

    lowered = SymbolicGraph(metadata={**graph.metadata, "planned_strategy": strategy})
    for index in graph.indices.values():
        lowered.add_index(index)
    for tensor in graph.tensors.values():
        lowered.add_tensor(tensor)
    reserved = set(graph.tensors) | set(graph.operations)
    sources: dict[str, str] = {}
    for operation in graph.operations.values():
        if isinstance(operation, ContractionNode):
            sources.update(_lower_contraction(lowered, operation, strategy, configured, reserved))
        else:
            lowered.add_operation(operation)
            sources[operation.name] = operation.name

    steps, cost = _build_steps_and_cost(lowered, sources, configured)
    plan = SymbolicExecutionPlan(
        graph=lowered,
        steps=steps,
        cost=cost,
        strategy=strategy,
        precision_bytes=configured.precision_bytes,
        max_intermediate_elements=configured.max_intermediate_elements,
        device_profile=configured.device_profile,
        input_device=configured.input_device,
        output_device=configured.output_device,
        numerical_policy=configured.numerical_policy,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        metadata={
            "source_operation_count": len(graph.operations),
            "input_network_metadata": dict(graph.metadata),
            "selection_reason": (
                f"deterministic {strategy} pair selection"
                + (" after requested-strategy fallback" if fallback_used else "")
            ),
        },
    )
    plan.validate()
    return plan
