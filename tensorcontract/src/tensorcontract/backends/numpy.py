"""NumPy reference implementation of the execution backend protocol."""

from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter_ns, time_ns

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tensorcontract.symbolics.errors import (
    DimensionMismatchError,
    MissingValueError,
    SymbolicValidationError,
)
from tensorcontract.symbolics.ir import (
    ContractionNode,
    ElementwiseKind,
    ElementwiseNode,
    ReductionNode,
    SymbolicGraph,
    TransposeNode,
)
from tensorcontract.buffers import (
    BufferPoolError,
    BufferSpec,
    PooledExecution,
    ReusableBufferPool,
)
from tensorcontract.liveness import analyze_plan_liveness
from tensorcontract.symbolics.planner import SymbolicExecutionPlan

from .base import BackendExecutionError
from .lowering import recognize_batched_matmul
from .trace import (
    ExecutionTrace,
    common_attribute,
    describe_tensor,
    record_logical_allocation,
    record_logical_release,
)


class NumPyBackend:
    """Correctness-oriented interpreter for the current symbolic IR."""

    name = "numpy"

    def __init__(self, *, enable_batched_matmul: bool = True) -> None:
        self.enable_batched_matmul = enable_batched_matmul

    def contraction_implementation(
        self,
        graph: SymbolicGraph,
        operation: ContractionNode,
    ) -> str:
        """Return the selected eager implementation for debugging."""
        if self.enable_batched_matmul and recognize_batched_matmul(graph, operation):
            return "batched-matmul"
        return "einsum"

    def execute_all(
        self,
        graph: SymbolicGraph,
        bindings: Mapping[str, ArrayLike],
        *,
        trace: ExecutionTrace | None = None,
    ) -> dict[str, NDArray[np.generic]]:
        """Validate and execute every graph operation in dependency order."""
        graph.validate()
        values = self._bind_inputs(graph, bindings)
        if trace is not None:
            for name in graph.tensors:
                record_logical_allocation(
                    trace,
                    describe_tensor(name, values[name], graph.value_indices(name)),
                    source="binding",
                )
        for name, operation in graph.operations.items():
            if trace is not None:
                input_records = tuple(
                    describe_tensor(
                        dependency,
                        values[dependency],
                        graph.value_indices(dependency),
                    )
                    for dependency in operation.dependencies
                )
                wall_started = time_ns()
                monotonic_started = perf_counter_ns()
            try:
                if isinstance(operation, ContractionNode):
                    values[name] = self._contraction(graph, operation, values)
                elif isinstance(operation, TransposeNode):
                    source_indices = graph.value_indices(operation.input)
                    axes = tuple(source_indices.index(index) for index in operation.output_indices)
                    values[name] = np.asarray(np.transpose(values[operation.input], axes))
                elif isinstance(operation, ElementwiseNode):
                    values[name] = self._elementwise(operation, values)
                elif isinstance(operation, ReductionNode):
                    source_indices = graph.value_indices(operation.input)
                    axes = tuple(source_indices.index(index) for index in operation.reduced_indices)
                    values[name] = np.asarray(np.sum(values[operation.input], axis=axes))
                else:  # pragma: no cover - current OperationNode is a closed union
                    raise SymbolicValidationError(
                        f"unsupported symbolic operation {type(operation).__name__}"
                    )
            except (BackendExecutionError, SymbolicValidationError):
                raise
            except Exception as error:
                raise BackendExecutionError(
                    self.name,
                    name,
                    type(operation).__name__,
                    operation.dependencies,
                    str(error),
                ) from error
            if trace is not None:
                duration = perf_counter_ns() - monotonic_started
                output_record = describe_tensor(
                    name, values[name], graph.value_indices(name)
                )
                records = input_records + (output_record,)
                trace.append_event(
                    kind="operation",
                    name=name,
                    operation_type=type(operation).__name__,
                    start_time_ns=wall_started,
                    end_time_ns=time_ns(),
                    duration_ns=duration,
                    inputs=input_records,
                    output=output_record,
                    device=common_attribute(records, "device"),
                    dtype=common_attribute(records, "dtype"),
                    estimated_flops=trace.estimated_flops(name),
                    estimated_bytes_read=(
                        None
                        if any(item.estimated_bytes is None for item in input_records)
                        else sum(item.estimated_bytes or 0 for item in input_records)
                    ),
                    estimated_bytes_written=output_record.estimated_bytes,
                )
                record_logical_allocation(trace, output_record, source="operation")
        return values

    def execute(
        self,
        graph: SymbolicGraph,
        bindings: Mapping[str, ArrayLike],
        output: str | None = None,
        *,
        trace: ExecutionTrace | None = None,
    ) -> NDArray[np.generic]:
        """Execute one selected output, inferring it only when unambiguous."""
        selected = output
        if selected is None:
            outputs = graph.output_names
            if len(outputs) != 1:
                raise MissingValueError(
                    f"output is ambiguous; graph has unconsumed values {list(outputs)}"
                )
            selected = outputs[0]
        if not graph.has_value(selected):
            raise MissingValueError(f"unknown requested output {selected!r}")
        values = self.execute_all(graph, bindings, trace=trace)
        result = values[selected]
        if trace is not None:
            for name, value in values.items():
                if name != selected:
                    record_logical_release(
                        trace,
                        describe_tensor(name, value, graph.value_indices(name)),
                    )
        return result

    def execute_plan_with_pool(
        self,
        plan: SymbolicExecutionPlan,
        bindings: Mapping[str, ArrayLike],
        output: str | None = None,
    ) -> PooledExecution:
        """Execute a symbolic plan with exact-spec intermediate buffer reuse."""
        plan.validate()
        selected = output
        if selected is None:
            outputs = plan.graph.output_names
            if len(outputs) != 1:
                raise MissingValueError(
                    f"output is ambiguous; graph has unconsumed values {list(outputs)}"
                )
            selected = outputs[0]
        if not plan.graph.has_value(selected):
            raise MissingValueError(f"unknown requested output {selected!r}")

        values = self._bind_inputs(plan.graph, bindings)
        pool = ReusableBufferPool()
        liveness = analyze_plan_liveness(plan)
        last_use = {item.name: item.last_use for item in liveness.lifetimes}
        for position, step in enumerate(plan.steps):
            operation = plan.graph.operations[step.name]
            arrays = tuple(values[name] for name in operation.dependencies)
            spec = self._buffer_spec(plan.graph, operation, arrays)
            destination = pool.acquire(
                step.name,
                spec,
                self._allocate_buffer,
                self._validate_buffer,
            )
            try:
                self._execute_into(plan.graph, operation, values, destination)
            except Exception:
                pool.release(step.name)
                raise
            values[step.name] = destination
            for dependency in dict.fromkeys(operation.dependencies):
                if last_use[dependency] == position:
                    if pool.owns(dependency):
                        pool.release(dependency)
                    del values[dependency]
        return PooledExecution(values[selected], pool.statistics())

    @staticmethod
    def _buffer_spec(
        graph: SymbolicGraph,
        operation: ContractionNode | TransposeNode | ElementwiseNode | ReductionNode,
        arrays: tuple[NDArray[np.generic], ...],
    ) -> BufferSpec:
        if isinstance(operation, ReductionNode):
            dtype = np.asarray(np.sum(np.empty((0,), dtype=arrays[0].dtype))).dtype
        else:
            dtype = np.result_type(*(array.dtype for array in arrays))
        layout = str(operation.metadata.get("layout", "c-contiguous"))
        if layout not in ("c-contiguous", "f-contiguous"):
            raise BufferPoolError(
                f"NumPy pooled execution does not support layout {layout!r}"
            )
        return BufferSpec(
            shape=graph.value_shape(operation.name),
            dtype=dtype.str,
            device="cpu",
            layout=layout,
            itemsize_bytes=dtype.itemsize,
        )

    @staticmethod
    def _allocate_buffer(spec: BufferSpec) -> NDArray[np.generic]:
        order = "C" if spec.layout == "c-contiguous" else "F"
        return np.empty(spec.shape, dtype=np.dtype(spec.dtype), order=order)

    @staticmethod
    def _validate_buffer(value: object, spec: BufferSpec) -> bool:
        if not isinstance(value, np.ndarray):
            return False
        layout_matches = (
            value.flags.c_contiguous
            if spec.layout == "c-contiguous"
            else value.flags.f_contiguous
        )
        return (
            value.shape == spec.shape
            and value.dtype == np.dtype(spec.dtype)
            and layout_matches
        )

    def _execute_into(
        self,
        graph: SymbolicGraph,
        operation: ContractionNode | TransposeNode | ElementwiseNode | ReductionNode,
        values: Mapping[str, NDArray[np.generic]],
        output: NDArray[np.generic],
    ) -> None:
        if isinstance(operation, ContractionNode):
            lowering = (
                recognize_batched_matmul(graph, operation)
                if self.enable_batched_matmul
                else None
            )
            if lowering is not None:
                np.matmul(
                    values[lowering.left], values[lowering.right], out=output
                )
                return
            signatures = tuple(
                graph.value_indices(name) for name in operation.inputs
            )
            names = tuple(
                dict.fromkeys(index for signature in signatures for index in signature)
            )
            labels = {name: position for position, name in enumerate(names)}
            arguments: list[object] = []
            for dependency, signature in zip(operation.inputs, signatures):
                arguments.extend(
                    (values[dependency], [labels[index] for index in signature])
                )
            arguments.append([labels[index] for index in operation.output_indices])
            np.einsum(*arguments, optimize=False, out=output)
            return
        if isinstance(operation, TransposeNode):
            source_indices = graph.value_indices(operation.input)
            axes = tuple(
                source_indices.index(index) for index in operation.output_indices
            )
            np.copyto(output, np.transpose(values[operation.input], axes))
            return
        if isinstance(operation, ElementwiseNode):
            arrays = tuple(values[name] for name in operation.inputs)
            np.copyto(output, arrays[0])
            function = (
                np.add if operation.operation == ElementwiseKind.ADD else np.multiply
            )
            for array in arrays[1:]:
                function(output, array, out=output)
            return
        if isinstance(operation, ReductionNode):
            source_indices = graph.value_indices(operation.input)
            axes = tuple(
                source_indices.index(index) for index in operation.reduced_indices
            )
            np.sum(values[operation.input], axis=axes, out=output)
            return
        raise SymbolicValidationError(
            f"unsupported symbolic operation {type(operation).__name__}"
        )

    @staticmethod
    def _bind_inputs(
        graph: SymbolicGraph,
        bindings: Mapping[str, ArrayLike],
    ) -> dict[str, NDArray[np.generic]]:
        values: dict[str, NDArray[np.generic]] = {}
        for name in graph.tensors:
            if name not in bindings:
                raise MissingValueError(f"missing NumPy binding for symbolic tensor {name!r}")
            try:
                value = np.asarray(bindings[name])
            except Exception as error:
                raise BackendExecutionError(
                    "numpy", name, "SymbolicTensor", (name,), str(error)
                ) from error
            expected = graph.value_shape(name)
            if value.shape != expected:
                raise DimensionMismatchError(
                    f"NumPy binding for tensor {name!r} has shape {value.shape}, expected {expected}"
                )
            values[name] = value
        return values

    def _contraction(
        self,
        graph: SymbolicGraph,
        operation: ContractionNode,
        values: Mapping[str, NDArray[np.generic]],
    ) -> NDArray[np.generic]:
        lowering = (
            recognize_batched_matmul(graph, operation)
            if self.enable_batched_matmul
            else None
        )
        if lowering is not None:
            return np.asarray(
                np.matmul(values[lowering.left], values[lowering.right])
            )
        signatures = tuple(graph.value_indices(name) for name in operation.inputs)
        names = tuple(dict.fromkeys(index for signature in signatures for index in signature))
        labels = {name: position for position, name in enumerate(names)}
        arguments: list[object] = []
        for dependency, signature in zip(operation.inputs, signatures):
            arguments.extend(
                (values[dependency], [labels[index] for index in signature])
            )
        arguments.append([labels[index] for index in operation.output_indices])
        return np.asarray(np.einsum(*arguments, optimize=False))

    @staticmethod
    def _elementwise(
        operation: ElementwiseNode,
        values: Mapping[str, NDArray[np.generic]],
    ) -> NDArray[np.generic]:
        arrays = tuple(values[name] for name in operation.inputs)
        result = arrays[0].copy()
        function = np.add if operation.operation == ElementwiseKind.ADD else np.multiply
        for array in arrays[1:]:
            result = function(result, array)
        return np.asarray(result)
