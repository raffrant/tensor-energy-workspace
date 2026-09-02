"""Optional, contraction-only NVIDIA cuTensorNet execution adapter.

The module itself is safe to import without cuQuantum.  The optional runtime is
loaded only when :class:`CuTensorNetBackend` is instantiated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from importlib import import_module
import math
from time import perf_counter_ns, time_ns
from typing import Any

from tensorcontract.symbolics.errors import (
    DimensionMismatchError,
    MissingValueError,
    SymbolicValidationError,
)
from tensorcontract.symbolics.ir import ContractionNode, SymbolicGraph

from .base import BackendExecutionError, BackendUnavailableError
from .trace import (
    ExecutionTrace,
    common_attribute,
    describe_tensor,
    record_logical_allocation,
    record_logical_release,
)


@dataclass(frozen=True, slots=True)
class CuTensorNetOptimizerReport:
    """Portable subset of cuTensorNet optimizer information."""

    operation: str
    path: tuple[tuple[int, int], ...]
    slices: tuple[tuple[str, int], ...]
    num_slices: int
    largest_intermediate_elements: float | None
    optimized_flops: float | None
    workspace_limit: str | int | None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["path"] = [list(pair) for pair in self.path]
        value["slices"] = [list(item) for item in self.slices]
        return value


class CuTensorNetBackend:
    """Execute contraction-only symbolic graphs through cuQuantum.

    TensorContract still owns the IR, optional pairwise plan, and trace.  This
    adapter delegates each :class:`ContractionNode` to the public
    ``cuquantum.contract`` API and records the optimizer's path and slicing
    report when returned.  Transposes, reductions, and elementwise nodes are
    deliberately rejected in this first adapter.
    """

    name = "cutensornet"

    def __init__(
        self,
        *,
        device_id: int = 0,
        memory_limit: str | int | None = None,
        blocking: bool = True,
        optimize: Any = None,
    ) -> None:
        if device_id < 0:
            raise ValueError("cuTensorNet device_id must be nonnegative")
        try:
            self._api = import_module("cuquantum")
        except (ImportError, OSError) as error:
            raise BackendUnavailableError(
                "cuTensorNet requires NVIDIA cuQuantum; install "
                "tensorcontract[cutensornet] and verify that nvidia-smi works"
            ) from error
        if not callable(getattr(self._api, "contract", None)):
            raise BackendUnavailableError(
                "the installed cuQuantum package does not expose cuquantum.contract; "
                "install a supported cuquantum-python package"
            )
        self.device_id = device_id
        self.memory_limit = memory_limit
        self.blocking = blocking
        self.optimize = optimize
        self.optimizer_reports: dict[str, CuTensorNetOptimizerReport] = {}

    def _network_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "device_id": self.device_id,
            "blocking": self.blocking,
        }
        if self.memory_limit is not None:
            options["memory_limit"] = self.memory_limit
        return options

    @staticmethod
    def _validate_operation_set(graph: SymbolicGraph) -> None:
        unsupported = tuple(
            f"{name}:{type(operation).__name__}"
            for name, operation in graph.operations.items()
            if not isinstance(operation, ContractionNode)
        )
        if unsupported:
            raise SymbolicValidationError(
                "the cuTensorNet adapter currently supports ContractionNode only; "
                f"unsupported operations: {list(unsupported)}"
            )

    @staticmethod
    def _arguments(
        graph: SymbolicGraph,
        operation: ContractionNode,
        values: Mapping[str, Any],
    ) -> list[Any]:
        arguments: list[Any] = []
        for dependency in operation.inputs:
            arguments.extend((values[dependency], list(graph.value_indices(dependency))))
        arguments.append(list(operation.output_indices))
        return arguments

    def _report(self, operation: str, info: Any) -> CuTensorNetOptimizerReport:
        def optional_float(name: str) -> float | None:
            value = getattr(info, name, None)
            if value is None:
                return None
            converted = float(value)
            return converted if math.isfinite(converted) else None

        return CuTensorNetOptimizerReport(
            operation=operation,
            path=tuple(tuple(int(item) for item in pair) for pair in getattr(info, "path", ())),
            slices=tuple(
                (str(mode), int(extent)) for mode, extent in getattr(info, "slices", ())
            ),
            num_slices=int(getattr(info, "num_slices", 1)),
            largest_intermediate_elements=optional_float("largest_intermediate"),
            optimized_flops=optional_float("opt_cost"),
            workspace_limit=self.memory_limit,
        )

    def execute_all(
        self,
        graph: SymbolicGraph,
        bindings: Mapping[str, Any],
        *,
        trace: ExecutionTrace | None = None,
    ) -> dict[str, Any]:
        graph.validate()
        self._validate_operation_set(graph)
        values = self._bind_inputs(graph, bindings)
        self.optimizer_reports = {}
        if trace is not None:
            trace.metadata.update(
                cutensornet_device_id=self.device_id,
                cutensornet_memory_limit=self.memory_limit,
                cutensornet_blocking=self.blocking,
                cutensornet_optimizer_policy=(
                    "library-default" if self.optimize is None else "configured"
                ),
                cutensornet_workspace_bytes=None,
                cutensornet_workspace_note=(
                    "the high-level cuquantum.contract API does not report actual "
                    "workspace allocation"
                ),
            )
            for name in graph.tensors:
                record_logical_allocation(
                    trace,
                    describe_tensor(name, values[name], graph.value_indices(name)),
                    source="binding",
                )

        for name, operation in graph.operations.items():
            input_records = tuple(
                describe_tensor(dependency, values[dependency], graph.value_indices(dependency))
                for dependency in operation.inputs
            )
            wall_started = time_ns()
            monotonic_started = perf_counter_ns()
            try:
                result, info = self._api.contract(
                    *self._arguments(graph, operation, values),
                    options=self._network_options(),
                    optimize=self.optimize,
                    return_info=True,
                )
            except Exception as error:
                raise BackendExecutionError(
                    self.name,
                    name,
                    type(operation).__name__,
                    operation.dependencies,
                    f"{error}; verify the NVIDIA driver, CUDA runtime, cuQuantum "
                    "installation, and configured memory limit",
                ) from error
            duration = perf_counter_ns() - monotonic_started
            values[name] = result
            report = self._report(name, info)
            self.optimizer_reports[name] = report
            if trace is not None:
                output_record = describe_tensor(name, result, graph.value_indices(name))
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
                    device=f"cuda:{self.device_id}",
                    dtype=common_attribute(records, "dtype"),
                    estimated_flops=trace.estimated_flops(name),
                    estimated_bytes_read=(
                        None
                        if any(item.estimated_bytes is None for item in input_records)
                        else sum(item.estimated_bytes or 0 for item in input_records)
                    ),
                    estimated_bytes_written=output_record.estimated_bytes,
                    metadata={
                        "implementation": "cuquantum.contract",
                        "duration_scope": (
                            "blocking_execution"
                            if self.blocking
                            else "host_submission_only"
                        ),
                        "optimizer": report.to_dict(),
                        "operand_storage_devices": [item.device for item in input_records],
                        "output_storage_device": output_record.device,
                    },
                )
                record_logical_allocation(trace, output_record, source="operation")
        return values

    def execute(
        self,
        graph: SymbolicGraph,
        bindings: Mapping[str, Any],
        output: str | None = None,
        *,
        trace: ExecutionTrace | None = None,
    ) -> Any:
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
                        trace, describe_tensor(name, value, graph.value_indices(name))
                    )
        return result

    @staticmethod
    def _bind_inputs(graph: SymbolicGraph, bindings: Mapping[str, Any]) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for name in graph.tensors:
            if name not in bindings:
                raise MissingValueError(
                    f"missing cuTensorNet binding for symbolic tensor {name!r}"
                )
            value = bindings[name]
            shape = tuple(int(dimension) for dimension in getattr(value, "shape", ()))
            expected = graph.value_shape(name)
            if shape != expected:
                raise DimensionMismatchError(
                    f"cuTensorNet binding for tensor {name!r} has shape {shape}, "
                    f"expected {expected}"
                )
            values[name] = value
        return values


__all__ = ["CuTensorNetBackend", "CuTensorNetOptimizerReport"]
