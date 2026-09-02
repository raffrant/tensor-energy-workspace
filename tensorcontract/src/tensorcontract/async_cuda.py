"""Optional dependency-safe asynchronous scheduler for one CUDA device."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter, perf_counter_ns, time_ns
from typing import Any, Mapping

from .backends.base import ExecutionBackend
from .backends.numpy import NumPyBackend
from .backends.trace import (
    ExecutionTrace,
    TensorTraceRecord,
    describe_tensor,
    record_synchronization,
)
from .execution_dag import (
    ExecutionDAG,
    ExecutionDAGError,
    ExecutionDAGResult,
    ExecutionOperationKind,
    execute_dag_compute_node,
    execute_execution_dag,
)


class AsyncCUDASchedulingError(RuntimeError):
    """Raised when asynchronous execution is required but cannot be used."""


@dataclass(frozen=True, slots=True)
class AsyncCUDAOptions:
    """Configuration for explicit streams on one CUDA device."""

    compute_streams: int = 2
    use_copy_stream: bool = True
    stream_priority: int = 0
    allow_fallback: bool = True

    def __post_init__(self) -> None:
        if self.compute_streams < 1:
            raise ValueError("compute_streams must be positive")


@dataclass(frozen=True, slots=True)
class AsyncScheduleEntry:
    """Static node-to-stream assignment independent of CUDA availability."""

    node_id: str
    stream_kind: str
    stream_index: int | None
    dependencies: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AsyncSchedulePlan:
    """Inspectable stream assignments and independent compute pairs."""

    entries: tuple[AsyncScheduleEntry, ...]
    independent_operation_pairs: tuple[tuple[str, str], ...]

    @property
    def has_exploitable_parallelism(self) -> bool:
        return bool(self.independent_operation_pairs)


@dataclass(frozen=True, slots=True)
class AsyncCUDAExecution:
    """Result, trace, scheduling mode, and measured synchronized wall time."""

    result: ExecutionDAGResult
    trace: ExecutionTrace
    schedule_plan: AsyncSchedulePlan
    execution_mode: str
    fallback_reason: str | None
    wall_time_seconds: float
    compute_stream_count: int
    copy_stream_count: int


def build_async_schedule(
    dag: ExecutionDAG,
    *,
    compute_streams: int = 2,
    use_copy_stream: bool = True,
) -> AsyncSchedulePlan:
    """Assign compute/copy nodes and expose dependency-independent pairs."""
    if compute_streams < 1:
        raise ValueError("compute_streams must be positive")
    dag.validate()
    schedule = dag.schedule()
    compute_kinds = {
        ExecutionOperationKind.CONTRACTION,
        ExecutionOperationKind.TRANSPOSE,
        ExecutionOperationKind.REDUCTION,
        ExecutionOperationKind.ELEMENTWISE,
    }
    entries: list[AsyncScheduleEntry] = []
    compute_position = 0
    for node in schedule:
        if node.kind is ExecutionOperationKind.COPY and use_copy_stream:
            kind, index = "copy", 0
        elif node.kind in compute_kinds or node.kind is ExecutionOperationKind.COPY:
            kind, index = "compute", compute_position % compute_streams
            compute_position += 1
        else:
            kind, index = "host", None
        entries.append(AsyncScheduleEntry(node.node_id, kind, index, node.dependencies))

    ancestors: dict[str, set[str]] = {}
    for node in schedule:
        closure = set(node.dependencies)
        for dependency in node.dependencies:
            closure.update(ancestors[dependency])
        ancestors[node.node_id] = closure
    executable = tuple(
        node for node in schedule
        if node.kind in compute_kinds or node.kind is ExecutionOperationKind.COPY
    )
    independent = tuple(
        (left.node_id, right.node_id)
        for position, left in enumerate(executable)
        for right in executable[position + 1:]
        if left.node_id not in ancestors[right.node_id]
        and right.node_id not in ancestors[left.node_id]
    )
    return AsyncSchedulePlan(tuple(entries), independent)


class AsyncCUDAScheduler:
    """Enqueue a validated DAG on explicit PyTorch CUDA streams."""

    def __init__(self, options: AsyncCUDAOptions | None = None) -> None:
        self.options = options or AsyncCUDAOptions()

    def execute(
        self,
        dag: ExecutionDAG,
        bindings: Mapping[str, Any],
        *,
        fallback_backend: ExecutionBackend | None = None,
    ) -> AsyncCUDAExecution:
        dag.validate()
        schedule_plan = build_async_schedule(
            dag,
            compute_streams=self.options.compute_streams,
            use_copy_stream=self.options.use_copy_stream,
        )
        torch, reason = self._cuda_runtime(bindings)
        if reason is not None:
            return self._fallback(
                dag,
                bindings,
                schedule_plan,
                fallback_backend or NumPyBackend(),
                reason,
            )
        assert torch is not None
        from .backends.torch import TorchBackend

        external_names = tuple(
            node.outputs[0]
            for node in dag.nodes
            if node.kind is ExecutionOperationKind.ALLOCATE
            and bool(node.attributes.get("external_binding", False))
        )
        device = bindings[external_names[0]].device
        compute_streams = tuple(
            torch.cuda.Stream(
                device=device,
                priority=self.options.stream_priority,
            )
            for _ in range(self.options.compute_streams)
        )
        copy_stream = (
            torch.cuda.Stream(device=device, priority=self.options.stream_priority)
            if self.options.use_copy_stream
            else None
        )
        backend = TorchBackend(device=device)
        trace = ExecutionTrace.start(
            "torch-cuda-async",
            metadata={
                "execution_mode": "cuda-async",
                "dependency_source": "ExecutionDAG",
                "compute_stream_count": len(compute_streams),
                "copy_stream_count": int(copy_stream is not None),
                "stream_priority": self.options.stream_priority,
                "stream_priority_is_hint": True,
                "has_exploitable_parallelism": schedule_plan.has_exploitable_parallelism,
            },
        )
        stream_by_entry = {
            entry.node_id: (
                None
                if entry.stream_kind == "host"
                else copy_stream
                if entry.stream_kind == "copy"
                else compute_streams[entry.stream_index or 0]
            )
            for entry in schedule_plan.entries
        }
        node_events: dict[str, tuple[Any, ...]] = {}
        values: dict[str, Any] = {}
        allocated: set[str] = set()
        peak_live_values = 0
        started = perf_counter()
        schedule = dag.schedule()
        for node in schedule:
            if node.kind is ExecutionOperationKind.ALLOCATE:
                name = node.outputs[0]
                allocated.add(name)
                if bool(node.attributes.get("external_binding", False)):
                    values[name] = bindings[name]
                    tensor = describe_tensor(
                        name,
                        values[name],
                        tuple(node.attributes.get("indices", ())),
                    )
                else:
                    tensor = TensorTraceRecord(
                        name,
                        tuple(int(item) for item in node.attributes.get("shape", ())),
                        (),
                        "unknown-until-produced",
                        str(device),
                        None,
                    )
                _append_instant_event(
                    trace,
                    "allocation",
                    node.node_id,
                    output=tensor,
                    device=str(device),
                    metadata={
                        "logical": True,
                        "physical_allocation_known": False,
                        "dag_dependencies": list(node.dependencies),
                    },
                )
                node_events[node.node_id] = _dependency_events(
                    node.dependencies, node_events
                )
            elif node.kind is ExecutionOperationKind.FREE:
                name = node.inputs[0]
                tensor = describe_tensor(name, values[name], ())
                _append_instant_event(
                    trace,
                    "release",
                    node.node_id,
                    inputs=(tensor,),
                    device=str(device),
                    metadata={
                        "logical": True,
                        "physical_release_known": False,
                        "dag_dependencies": list(node.dependencies),
                    },
                )
                values.pop(name)
                allocated.discard(name)
                node_events[node.node_id] = _dependency_events(
                    node.dependencies, node_events
                )
            else:
                stream = stream_by_entry[node.node_id]
                assert stream is not None
                dependency_events: list[tuple[str, Any]] = []
                seen_events: set[int] = set()
                for dependency in node.dependencies:
                    for event in node_events.get(dependency, ()):
                        identity = id(event)
                        if identity not in seen_events:
                            seen_events.add(identity)
                            dependency_events.append((dependency, event))
                for dependency, event in dependency_events:
                    stream.wait_event(event)
                    _append_instant_event(
                        trace,
                        "synchronization",
                        f"wait:{dependency}->{node.node_id}",
                        device=str(device),
                        metadata={
                            "reason": "preserve DAG dependency across CUDA streams",
                            "dependency": dependency,
                            "consumer": node.node_id,
                            "target_stream": int(stream.cuda_stream),
                            "host_blocking": False,
                        },
                    )
                input_records = tuple(
                    describe_tensor(name, values[name], ()) for name in node.inputs
                )
                wall_started = time_ns()
                enqueue_started = perf_counter_ns()
                with torch.cuda.stream(stream):
                    for name in node.inputs:
                        values[name].record_stream(stream)
                    output = execute_dag_compute_node(dag, node, backend, values)
                    output.record_stream(stream)
                    values[node.outputs[0]] = output
                    completion = torch.cuda.Event()
                    completion.record(stream)
                node_events[node.node_id] = (completion,)
                output_record = describe_tensor(node.outputs[0], output, ())
                trace.append_event(
                    kind="operation",
                    name=node.node_id,
                    operation_type=node.kind.value,
                    start_time_ns=wall_started,
                    end_time_ns=time_ns(),
                    duration_ns=perf_counter_ns() - enqueue_started,
                    inputs=input_records,
                    output=output_record,
                    device=str(device),
                    dtype=output_record.dtype,
                    estimated_bytes_read=(
                        None
                        if any(item.estimated_bytes is None for item in input_records)
                        else sum(item.estimated_bytes or 0 for item in input_records)
                    ),
                    estimated_bytes_written=output_record.estimated_bytes,
                    metadata={
                        "duration_scope": "host_enqueue_only",
                        "stream_kind": next(
                            entry.stream_kind
                            for entry in schedule_plan.entries
                            if entry.node_id == node.node_id
                        ),
                        "stream_id": int(stream.cuda_stream),
                        "dag_dependencies": list(node.dependencies),
                    },
                )
            peak_live_values = max(peak_live_values, len(allocated))

        record_synchronization(
            trace,
            name="cuda-final-completion",
            device=str(device),
            synchronize=lambda: torch.cuda.synchronize(device),
        )
        elapsed = perf_counter() - started
        trace.finish()
        result = ExecutionDAGResult(
            {name: values[name] for name in dag.output_names},
            tuple(node.node_id for node in schedule),
            peak_live_values,
        )
        return AsyncCUDAExecution(
            result,
            trace,
            schedule_plan,
            "cuda-async",
            None,
            elapsed,
            len(compute_streams),
            int(copy_stream is not None),
        )

    @staticmethod
    def _cuda_runtime(bindings: Mapping[str, Any]) -> tuple[Any | None, str | None]:
        try:
            import torch
        except (ImportError, OSError):
            return None, "PyTorch is unavailable"
        if not torch.cuda.is_available():
            return None, "PyTorch CUDA is unavailable"
        if not bindings:
            return None, "no CUDA input bindings were supplied"
        values = tuple(bindings.values())
        if any(not isinstance(value, torch.Tensor) for value in values):
            return None, "not all bindings are PyTorch tensors"
        if any(value.device.type != "cuda" for value in values):
            return None, "not all bindings are CUDA tensors"
        devices = {str(value.device) for value in values}
        if len(devices) != 1:
            return None, "bindings span multiple CUDA devices"
        return torch, None

    def _fallback(
        self,
        dag: ExecutionDAG,
        bindings: Mapping[str, Any],
        schedule_plan: AsyncSchedulePlan,
        backend: ExecutionBackend,
        reason: str,
    ) -> AsyncCUDAExecution:
        if not self.options.allow_fallback:
            raise AsyncCUDASchedulingError(
                f"CUDA asynchronous execution unavailable: {reason}"
            )
        trace = ExecutionTrace.start(
            backend.name,
            metadata={
                "execution_mode": "single-stream-fallback",
                "requested_execution_mode": "cuda-async",
                "fallback_reason": reason,
                "has_exploitable_parallelism": schedule_plan.has_exploitable_parallelism,
            },
        )
        started = perf_counter()
        result = execute_execution_dag(dag, backend, bindings)
        elapsed = perf_counter() - started
        trace.finish()
        return AsyncCUDAExecution(
            result,
            trace,
            schedule_plan,
            "single-stream-fallback",
            reason,
            elapsed,
            0,
            0,
        )


def _append_instant_event(
    trace: ExecutionTrace,
    kind: str,
    name: str,
    **fields: Any,
) -> None:
    timestamp = time_ns()
    trace.append_event(
        kind=kind,
        name=name,
        start_time_ns=timestamp,
        end_time_ns=timestamp,
        duration_ns=0,
        **fields,
    )


def _dependency_events(
    dependencies: tuple[str, ...],
    node_events: Mapping[str, tuple[Any, ...]],
) -> tuple[Any, ...]:
    result: list[Any] = []
    seen: set[int] = set()
    for dependency in dependencies:
        for event in node_events.get(dependency, ()):
            identity = id(event)
            if identity not in seen:
                seen.add(identity)
                result.append(event)
    return tuple(result)


__all__ = [
    "AsyncCUDAExecution",
    "AsyncCUDAOptions",
    "AsyncCUDAScheduler",
    "AsyncCUDASchedulingError",
    "AsyncScheduleEntry",
    "AsyncSchedulePlan",
    "build_async_schedule",
]
