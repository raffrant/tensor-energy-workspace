"""Stable, backend-neutral traces for symbolic execution plans."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from time import perf_counter_ns, time_ns
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from tensorcontract.symbolics.planner import SymbolicExecutionPlan

    from .base import ExecutionBackend


TRACE_SCHEMA_NAME = "tensorcontract.execution_trace"
TRACE_SCHEMA_VERSION = 1
TraceEventKind = Literal[
    "allocation", "operation", "release", "synchronization", "validation"
]
_EVENT_KINDS = {
    "allocation", "operation", "release", "synchronization", "validation"
}


@dataclass(frozen=True, slots=True)
class TensorTraceRecord:
    """Portable runtime description of one tensor value."""

    name: str
    shape: tuple[int, ...]
    indices: tuple[str, ...]
    dtype: str
    device: str
    estimated_bytes: int | None

    def __post_init__(self) -> None:
        if not self.name or any(dimension < 0 for dimension in self.shape):
            raise ValueError("traced tensors require a name and nonnegative shape")
        if self.estimated_bytes is not None and self.estimated_bytes < 0:
            raise ValueError("estimated tensor bytes must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["shape"] = list(self.shape)
        value["indices"] = list(self.indices)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TensorTraceRecord":
        return cls(
            str(value["name"]),
            tuple(int(item) for item in value["shape"]),
            tuple(str(item) for item in value["indices"]),
            str(value["dtype"]),
            str(value["device"]),
            None if value.get("estimated_bytes") is None else int(value["estimated_bytes"]),
        )


@dataclass(frozen=True, slots=True)
class NumericalValidationRecord:
    """Trusted-reference comparison attached to a completed trace."""

    reference: str
    passed: bool
    relative_error: float | None
    maximum_absolute_error: float
    relative_tolerance: float
    absolute_tolerance: float

    def __post_init__(self) -> None:
        values = (
            self.maximum_absolute_error,
            self.relative_tolerance,
            self.absolute_tolerance,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("validation errors and tolerances must be finite and nonnegative")
        if self.relative_error is not None and (
            not math.isfinite(self.relative_error) or self.relative_error < 0.0
        ):
            raise ValueError("relative_error must be finite and nonnegative when defined")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "NumericalValidationRecord":
        return cls(
            str(value["reference"]),
            bool(value["passed"]),
            None if value.get("relative_error") is None else float(value["relative_error"]),
            float(value["maximum_absolute_error"]),
            float(value["relative_tolerance"]),
            float(value["absolute_tolerance"]),
        )


@dataclass(frozen=True, slots=True)
class ExecutionTraceEvent:
    """One item in the trace's simple ordered event list."""

    sequence: int
    kind: TraceEventKind
    name: str
    backend: str
    start_time_ns: int
    end_time_ns: int
    duration_ns: int
    operation_type: str | None = None
    inputs: tuple[TensorTraceRecord, ...] = ()
    output: TensorTraceRecord | None = None
    device: str | None = None
    dtype: str | None = None
    estimated_flops: int | None = None
    estimated_bytes_read: int | None = None
    estimated_bytes_written: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        estimates = (
            self.estimated_flops,
            self.estimated_bytes_read,
            self.estimated_bytes_written,
        )
        if self.kind not in _EVENT_KINDS or not self.name or not self.backend:
            raise ValueError("trace event kind, name, or backend is invalid")
        if self.sequence < 0 or self.duration_ns < 0:
            raise ValueError("trace event sequence and duration must be nonnegative")
        if self.start_time_ns < 0 or self.end_time_ns < self.start_time_ns:
            raise ValueError("trace event timestamps are inconsistent")
        if any(value is not None and value < 0 for value in estimates):
            raise ValueError("trace event estimates must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["inputs"] = [item.to_dict() for item in self.inputs]
        value["output"] = None if self.output is None else self.output.to_dict()
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExecutionTraceEvent":
        kind = str(value["kind"])
        if kind not in _EVENT_KINDS:
            raise ValueError(f"unsupported trace event kind {kind!r}")
        output = value.get("output")
        return cls(
            sequence=int(value["sequence"]),
            kind=kind,  # type: ignore[arg-type]
            name=str(value["name"]),
            backend=str(value["backend"]),
            start_time_ns=int(value["start_time_ns"]),
            end_time_ns=int(value["end_time_ns"]),
            duration_ns=int(value["duration_ns"]),
            operation_type=(
                None if value.get("operation_type") is None else str(value["operation_type"])
            ),
            inputs=tuple(
                TensorTraceRecord.from_dict(item) for item in value.get("inputs", ())
            ),
            output=None if output is None else TensorTraceRecord.from_dict(output),
            device=None if value.get("device") is None else str(value["device"]),
            dtype=None if value.get("dtype") is None else str(value["dtype"]),
            estimated_flops=_optional_int(value.get("estimated_flops")),
            estimated_bytes_read=_optional_int(value.get("estimated_bytes_read")),
            estimated_bytes_written=_optional_int(value.get("estimated_bytes_written")),
            metadata=dict(value.get("metadata", {})),
        )


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


@dataclass
class ExecutionTrace:
    """Mutable recorder with stable, versioned JSON serialization."""

    backend: str
    start_time_ns: int
    end_time_ns: int | None = None
    events: list[ExecutionTraceEvent] = field(default_factory=list)
    validation: NumericalValidationRecord | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_name: str = TRACE_SCHEMA_NAME
    schema_version: int = TRACE_SCHEMA_VERSION
    _step_flops: dict[str, int] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.backend or self.start_time_ns < 0:
            raise ValueError("an execution trace requires a backend and valid start time")
        if self.end_time_ns is not None and self.end_time_ns < self.start_time_ns:
            raise ValueError("trace end_time_ns precedes its start")
        if self.schema_name != TRACE_SCHEMA_NAME:
            raise ValueError(f"unsupported trace schema {self.schema_name!r}")
        if self.schema_version != TRACE_SCHEMA_VERSION:
            raise ValueError(f"unsupported trace schema version {self.schema_version}")
        if [event.sequence for event in self.events] != list(range(len(self.events))):
            raise ValueError("trace event sequences must be contiguous and ordered")

    @classmethod
    def start(
        cls,
        backend: str,
        *,
        plan: "SymbolicExecutionPlan | None" = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ExecutionTrace":
        trace = cls(backend, time_ns(), metadata=dict(metadata or {}))
        if plan is not None:
            trace._step_flops = {step.name: step.estimated_flops for step in plan.steps}
            trace.metadata.update(
                plan_strategy=plan.strategy,
                plan_fallback_used=plan.fallback_used,
                plan_total_flops=plan.cost.total_flops,
                plan_peak_memory_bytes=plan.cost.peak_memory_bytes,
                plan_total_input_bytes_read=plan.cost.total_input_bytes_read,
                plan_total_output_bytes_written=plan.cost.total_output_bytes_written,
                plan_total_temporary_bytes=plan.cost.total_temporary_bytes,
                plan_arithmetic_intensity=plan.cost.arithmetic_intensity,
                plan_kernel_count=plan.cost.kernel_count,
                plan_total_host_device_transfer_bytes=(
                    plan.cost.total_host_device_transfer_bytes
                ),
                plan_total_layout_transformation_bytes=(
                    plan.cost.total_layout_transformation_bytes
                ),
                plan_estimated_layout_transformation_seconds=(
                    plan.cost.estimated_layout_transformation_seconds
                ),
                plan_estimated_runtime_seconds=plan.cost.estimated_runtime_seconds,
                plan_runtime_prediction_source=plan.cost.runtime_prediction_source,
                plan_step_count=len(plan.steps),
            )
            if plan.numerical_policy is not None:
                trace.metadata["plan_numerical_policy"] = (
                    plan.numerical_policy.to_dict()
                )
        return trace

    def estimated_flops(self, operation_name: str) -> int | None:
        return self._step_flops.get(operation_name)

    def append_event(self, **fields: Any) -> ExecutionTraceEvent:
        event = ExecutionTraceEvent(sequence=len(self.events), backend=self.backend, **fields)
        self.events.append(event)
        return event

    def finish(self) -> None:
        self.end_time_ns = time_ns()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_name": self.schema_name,
            "schema_version": self.schema_version,
            "backend": self.backend,
            "start_time_ns": self.start_time_ns,
            "end_time_ns": self.end_time_ns,
            "events": [event.to_dict() for event in self.events],
            "validation": None if self.validation is None else asdict(self.validation),
            "metadata": self.metadata,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExecutionTrace":
        if value.get("schema_name") != TRACE_SCHEMA_NAME:
            raise ValueError(f"unsupported trace schema {value.get('schema_name')!r}")
        if value.get("schema_version") != TRACE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported trace schema version {value.get('schema_version')!r}"
            )
        validation = value.get("validation")
        return cls(
            backend=str(value["backend"]),
            start_time_ns=int(value["start_time_ns"]),
            end_time_ns=_optional_int(value.get("end_time_ns")),
            events=[ExecutionTraceEvent.from_dict(item) for item in value["events"]],
            validation=(
                None if validation is None else NumericalValidationRecord.from_dict(validation)
            ),
            metadata=dict(value.get("metadata", {})),
            schema_name=str(value["schema_name"]),
            schema_version=int(value["schema_version"]),
        )

    @classmethod
    def from_json(cls, payload: str) -> "ExecutionTrace":
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise ValueError("execution trace JSON must contain an object")
        return cls.from_dict(value)

    def write_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return output

    @classmethod
    def read_json(cls, path: str | Path) -> "ExecutionTrace":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class TracedExecution:
    """An unchanged numerical result paired with its trace."""

    value: Any
    trace: ExecutionTrace


def describe_tensor(name: str, value: Any, indices: tuple[str, ...]) -> TensorTraceRecord:
    """Describe an array-like value without importing its optional backend."""
    shape = tuple(int(dimension) for dimension in getattr(value, "shape", ()))
    dtype = str(getattr(value, "dtype", type(value).__name__))
    device_value = getattr(value, "device", None)
    nbytes = getattr(value, "nbytes", None)
    if nbytes is None and hasattr(value, "numel") and hasattr(value, "element_size"):
        nbytes = int(value.numel()) * int(value.element_size())
    return TensorTraceRecord(
        name,
        shape,
        indices,
        dtype,
        "cpu" if device_value is None else str(device_value),
        None if nbytes is None else int(nbytes),
    )


def common_attribute(records: tuple[TensorTraceRecord, ...], name: str) -> str | None:
    values = {str(getattr(record, name)) for record in records}
    return None if not values else next(iter(values)) if len(values) == 1 else "mixed"


def record_logical_allocation(
    trace: ExecutionTrace, tensor: TensorTraceRecord, *, source: str
) -> None:
    timestamp = time_ns()
    trace.append_event(
        kind="allocation",
        name=tensor.name,
        start_time_ns=timestamp,
        end_time_ns=timestamp,
        duration_ns=0,
        output=tensor,
        device=tensor.device,
        dtype=tensor.dtype,
        estimated_bytes_written=tensor.estimated_bytes,
        metadata={
            "scope": "backend_logical_value",
            "source": source,
            "physical_allocation_known": False,
        },
    )


def record_logical_release(trace: ExecutionTrace, tensor: TensorTraceRecord) -> None:
    timestamp = time_ns()
    trace.append_event(
        kind="release",
        name=tensor.name,
        start_time_ns=timestamp,
        end_time_ns=timestamp,
        duration_ns=0,
        inputs=(tensor,),
        device=tensor.device,
        dtype=tensor.dtype,
        estimated_bytes_read=tensor.estimated_bytes,
        metadata={
            "scope": "backend_local_reference",
            "physical_release_known": False,
        },
    )


def record_synchronization(
    trace: ExecutionTrace, *, name: str, device: str, synchronize: Any
) -> None:
    wall_started = time_ns()
    started = perf_counter_ns()
    synchronize()
    trace.append_event(
        kind="synchronization",
        name=name,
        start_time_ns=wall_started,
        end_time_ns=time_ns(),
        duration_ns=perf_counter_ns() - started,
        device=device,
        metadata={"reason": "measure asynchronous backend operation"},
    )


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def record_validation(
    trace: ExecutionTrace,
    value: Any,
    reference: Any,
    *,
    reference_name: str,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> NumericalValidationRecord:
    actual = _as_numpy(value)
    expected = _as_numpy(reference)
    if actual.shape != expected.shape:
        raise ValueError(
            f"validation shape mismatch: result {actual.shape}, reference {expected.shape}"
        )
    difference = actual - expected
    numerator = float(np.linalg.norm(difference.reshape(-1)))
    denominator = float(np.linalg.norm(expected.reshape(-1)))
    validation = NumericalValidationRecord(
        reference_name,
        bool(np.allclose(actual, expected, rtol=relative_tolerance, atol=absolute_tolerance)),
        numerator / denominator if denominator > 0.0 else 0.0 if numerator == 0.0 else None,
        0.0 if difference.size == 0 else float(np.max(np.abs(difference))),
        relative_tolerance,
        absolute_tolerance,
    )
    timestamp = time_ns()
    result = describe_tensor("result", value, ())
    trace.append_event(
        kind="validation",
        name="numerical_validation",
        start_time_ns=timestamp,
        end_time_ns=timestamp,
        duration_ns=0,
        inputs=(result,),
        device=result.device,
        dtype=result.dtype,
        metadata=asdict(validation),
    )
    trace.validation = validation
    return validation


def execute_with_trace(
    backend: "ExecutionBackend",
    plan: "SymbolicExecutionPlan",
    bindings: Mapping[str, Any],
    output: str | None = None,
    *,
    reference: Any | None = None,
    reference_name: str = "trusted_reference",
    relative_tolerance: float = 1e-7,
    absolute_tolerance: float = 1e-12,
    metadata: Mapping[str, Any] | None = None,
) -> TracedExecution:
    """Execute a symbolic plan and return its unchanged result plus a trace."""
    if relative_tolerance < 0.0 or absolute_tolerance < 0.0:
        raise ValueError("validation tolerances must be nonnegative")
    trace = ExecutionTrace.start(backend.name, plan=plan, metadata=metadata)
    value = backend.execute(plan.graph, bindings, output, trace=trace)
    if reference is not None:
        record_validation(
            trace,
            value,
            reference,
            reference_name=reference_name,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
    trace.finish()
    return TracedExecution(value, trace)
