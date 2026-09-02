"""CUDA Graph capture for repeated fixed-shape Stage 13 execution DAGs."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from statistics import median
from time import perf_counter
from typing import Any, Callable, Mapping

from .execution_dag import ExecutionDAG, ExecutionDAGResult, execute_execution_dag


class CUDAGraphCaptureError(RuntimeError):
    """Raised when a workload cannot be captured or validated safely."""


class CUDAGraphInvalidated(CUDAGraphCaptureError):
    """Raised when replay inputs no longer match the capture contract."""


@dataclass(frozen=True, slots=True)
class CUDAGraphPolicy:
    """Capture behavior included in the fixed-workload identity."""

    input_mode: str = "static-copy"
    execution_policy: str = "single-stream-dag-v1"
    warmup_iterations: int = 3
    relative_tolerance: float = 1e-5
    absolute_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if self.input_mode not in ("static-copy", "direct"):
            raise ValueError("input_mode must be 'static-copy' or 'direct'")
        if not self.execution_policy:
            raise ValueError("execution_policy cannot be empty")
        if self.warmup_iterations < 1:
            raise ValueError("warmup_iterations must be positive")
        if self.relative_tolerance < 0.0 or self.absolute_tolerance < 0.0:
            raise ValueError("validation tolerances cannot be negative")


@dataclass(frozen=True, slots=True)
class TensorCaptureSignature:
    """Tensor properties that CUDA Graph replay requires to remain stable."""

    name: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: str
    device: str
    memory_address: int

    def __post_init__(self) -> None:
        if not self.name or any(dimension < 0 for dimension in self.shape):
            raise ValueError("capture signatures require a name and valid shape")
        if len(self.strides) != len(self.shape):
            raise ValueError("capture signatures require one stride per axis")
        if not self.dtype or not self.device or self.memory_address < 0:
            raise ValueError("capture signature dtype, device, and address are invalid")


@dataclass(frozen=True, slots=True)
class CUDAGraphCaptureKey:
    """Explicit identity of one captured fixed-memory execution."""

    dag_hash: str
    input_signatures: tuple[TensorCaptureSignature, ...]
    output_signature: TensorCaptureSignature
    execution_policy: str
    input_mode: str

    def __post_init__(self) -> None:
        if not self.dag_hash or not self.execution_policy:
            raise ValueError("capture key requires DAG hash and execution policy")


@dataclass(slots=True)
class CUDAGraphCaptureReport:
    """Capture validation and optional measured-benefit report."""

    capture_used: bool
    capture_time_seconds: float
    validation_passed: bool
    maximum_absolute_error: float
    relative_error: float
    key: CUDAGraphCaptureKey
    warmup_iterations: int
    replay_count: int = 0
    eager_launch_submission_seconds: float | None = None
    graph_launch_submission_seconds: float | None = None
    eager_end_to_end_seconds: float | None = None
    graph_end_to_end_seconds: float | None = None
    beneficial: bool | None = None
    limitations: list[str] = field(default_factory=list)

    def explain(self) -> str:
        lines = [
            f"CUDA Graph capture used: {self.capture_used}",
            f"execution policy: {self.key.execution_policy}",
            f"input mode: {self.key.input_mode}",
            f"DAG hash: {self.key.dag_hash}",
            f"capture seconds: {self.capture_time_seconds:.9g}",
            f"validation passed: {self.validation_passed}",
            f"maximum absolute error: {self.maximum_absolute_error:.6g}",
            f"relative error: {self.relative_error:.6g}",
            f"replay count: {self.replay_count}",
        ]
        if self.beneficial is None:
            lines.append("beneficial: unknown until benchmarked")
        else:
            lines.extend((
                f"eager launch submission seconds: {self.eager_launch_submission_seconds}",
                f"graph launch submission seconds: {self.graph_launch_submission_seconds}",
                f"eager end-to-end seconds: {self.eager_end_to_end_seconds}",
                f"graph end-to-end seconds: {self.graph_end_to_end_seconds}",
                f"beneficial for measured end-to-end workload: {self.beneficial}",
            ))
        lines.extend(f"limitation: {item}" for item in self.limitations)
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class CUDAGraphBenchmarkResult:
    """Separate launch-submission and synchronized end-to-end medians."""

    repeats: int
    eager_launch_submission_seconds: float
    graph_launch_submission_seconds: float
    eager_end_to_end_seconds: float
    graph_end_to_end_seconds: float

    @property
    def beneficial(self) -> bool:
        return self.graph_end_to_end_seconds < self.eager_end_to_end_seconds

    @property
    def launch_submission_ratio(self) -> float:
        return self.eager_launch_submission_seconds / self.graph_launch_submission_seconds

    @property
    def end_to_end_ratio(self) -> float:
        return self.eager_end_to_end_seconds / self.graph_end_to_end_seconds


class CapturedExecutionDAG:
    """In-process CUDA Graph plus stable tensors and replay contract."""

    def __init__(
        self,
        *,
        dag: ExecutionDAG,
        policy: CUDAGraphPolicy,
        graph: Any,
        stream: Any,
        static_bindings: Mapping[str, Any],
        captured_result: ExecutionDAGResult,
        report: CUDAGraphCaptureReport,
        torch_runtime: Any,
    ) -> None:
        self.dag = dag
        self.policy = policy
        self.graph = graph
        self.stream = stream
        self.static_bindings = dict(static_bindings)
        self.captured_result = captured_result
        self.report = report
        self._torch = torch_runtime

    def compatibility_reasons(
        self,
        bindings: Mapping[str, Any],
        *,
        execution_policy: str | None = None,
    ) -> tuple[str, ...]:
        """Return every reason a replay would invalidate the capture."""
        reasons: list[str] = []
        requested_policy = execution_policy or self.policy.execution_policy
        if requested_policy != self.policy.execution_policy:
            reasons.append(
                f"execution policy changed from {self.policy.execution_policy!r} "
                f"to {requested_policy!r}"
            )
        if set(bindings) != set(self.static_bindings):
            reasons.append("binding names changed")
            return tuple(reasons)
        captured = {item.name: item for item in self.report.key.input_signatures}
        for name in sorted(bindings):
            try:
                supplied = tensor_capture_signature(name, bindings[name])
            except (AttributeError, TypeError, ValueError) as error:
                reasons.append(f"binding {name!r} cannot be described: {error}")
                continue
            expected = captured[name]
            for field_name in ("shape", "strides", "dtype", "device"):
                if getattr(supplied, field_name) != getattr(expected, field_name):
                    reasons.append(
                        f"binding {name!r} {field_name} changed from "
                        f"{getattr(expected, field_name)!r} to "
                        f"{getattr(supplied, field_name)!r}"
                    )
            if (
                self.policy.input_mode == "direct"
                and supplied.memory_address != expected.memory_address
            ):
                reasons.append(
                    f"binding {name!r} memory address changed from "
                    f"{expected.memory_address} to {supplied.memory_address}"
                )
        return tuple(reasons)

    def replay(
        self,
        bindings: Mapping[str, Any],
        *,
        execution_policy: str | None = None,
        synchronize: bool = True,
    ) -> ExecutionDAGResult:
        reasons = self.compatibility_reasons(
            bindings, execution_policy=execution_policy
        )
        if reasons:
            raise CUDAGraphInvalidated("; ".join(reasons))
        with self._torch.cuda.stream(self.stream):
            if self.policy.input_mode == "static-copy":
                for name, source in bindings.items():
                    self.static_bindings[name].copy_(source)
            self.graph.replay()
        if synchronize:
            self.stream.synchronize()
        self.report.replay_count += 1
        return self.captured_result


def capture_execution_dag(
    dag: ExecutionDAG,
    bindings: Mapping[str, Any],
    *,
    policy: CUDAGraphPolicy | None = None,
) -> CapturedExecutionDAG:
    """Warm, validate, and capture one fixed-shape single-stream DAG."""
    selected_policy = policy or CUDAGraphPolicy()
    dag.validate()
    if len(dag.output_names) != 1:
        raise CUDAGraphCaptureError("CUDA Graph capture currently requires one DAG output")
    try:
        import torch
    except (ImportError, OSError) as error:
        raise CUDAGraphCaptureError("PyTorch is unavailable") from error
    if not torch.cuda.is_available():
        raise CUDAGraphCaptureError("PyTorch CUDA is unavailable")
    if not bindings:
        raise CUDAGraphCaptureError("capture requires input bindings")
    if any(not isinstance(value, torch.Tensor) for value in bindings.values()):
        raise CUDAGraphCaptureError("capture bindings must be PyTorch tensors")
    devices = {str(value.device) for value in bindings.values()}
    if len(devices) != 1 or any(value.device.type != "cuda" for value in bindings.values()):
        raise CUDAGraphCaptureError("capture bindings must share one CUDA device")
    if any(value.requires_grad for value in bindings.values()):
        raise CUDAGraphCaptureError("autograd inputs are outside the Stage 15 capture path")
    from .backends.torch import TorchBackend

    device = next(iter(bindings.values())).device
    static_bindings = (
        {name: value.clone() for name, value in bindings.items()}
        if selected_policy.input_mode == "static-copy"
        else dict(bindings)
    )
    input_signatures = tuple(
        tensor_capture_signature(name, static_bindings[name])
        for name in sorted(static_bindings)
    )
    dag_hash = sha256(dag.to_json(indent=None).encode("utf-8")).hexdigest()
    stream = torch.cuda.Stream(device=device)
    backend = TorchBackend(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(stream):
        eager_result = None
        for _ in range(selected_policy.warmup_iterations):
            eager_result = execute_execution_dag(dag, backend, static_bindings)
    stream.synchronize()
    assert eager_result is not None
    eager_reference = eager_result.output().detach().clone()
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    capture_started = perf_counter()
    try:
        with torch.cuda.graph(graph, stream=stream):
            captured_result = execute_execution_dag(dag, backend, static_bindings)
    except Exception as error:
        raise CUDAGraphCaptureError(
            f"CUDA Graph capture failed for the fixed DAG: {type(error).__name__}: {error}"
        ) from error
    capture_seconds = perf_counter() - capture_started
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    actual = captured_result.output()
    difference = actual - eager_reference
    maximum_absolute_error = float(difference.abs().max().item()) if difference.numel() else 0.0
    denominator = float(eager_reference.norm().item())
    numerator = float(difference.norm().item())
    relative_error = numerator / denominator if denominator > 0.0 else numerator
    validation_passed = bool(torch.allclose(
        actual,
        eager_reference,
        rtol=selected_policy.relative_tolerance,
        atol=selected_policy.absolute_tolerance,
    ))
    if not validation_passed:
        raise CUDAGraphCaptureError(
            "captured output failed eager-reference validation: "
            f"relative_error={relative_error}, max_error={maximum_absolute_error}"
        )
    output_signature = tensor_capture_signature(dag.output_names[0], actual)
    key = CUDAGraphCaptureKey(
        dag_hash,
        input_signatures,
        output_signature,
        selected_policy.execution_policy,
        selected_policy.input_mode,
    )
    limitations = [
        "capture object and CUDA memory addresses are process-local",
        "captured output storage is overwritten by every replay",
    ]
    if selected_policy.input_mode == "static-copy":
        limitations.append(
            "source binding addresses may change because data is staged into captured buffers"
        )
    report = CUDAGraphCaptureReport(
        True,
        capture_seconds,
        True,
        maximum_absolute_error,
        relative_error,
        key,
        selected_policy.warmup_iterations,
        replay_count=1,
        limitations=limitations,
    )
    return CapturedExecutionDAG(
        dag=dag,
        policy=selected_policy,
        graph=graph,
        stream=stream,
        static_bindings=static_bindings,
        captured_result=captured_result,
        report=report,
        torch_runtime=torch,
    )


def benchmark_cuda_graph_replay(
    captured: CapturedExecutionDAG,
    bindings: Mapping[str, Any],
    eager_runner: Callable[[], Any],
    *,
    repeats: int = 20,
) -> CUDAGraphBenchmarkResult:
    """Measure host submission separately from synchronized end-to-end time."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    reasons = captured.compatibility_reasons(bindings)
    if reasons:
        raise CUDAGraphInvalidated("; ".join(reasons))
    torch = captured._torch
    device = next(iter(captured.static_bindings.values())).device

    torch.cuda.synchronize(device)
    started = perf_counter()
    for _ in range(repeats):
        eager_runner()
    eager_launch = (perf_counter() - started) / repeats
    torch.cuda.synchronize(device)

    started = perf_counter()
    for _ in range(repeats):
        captured.replay(bindings, synchronize=False)
    graph_launch = (perf_counter() - started) / repeats
    torch.cuda.synchronize(device)

    eager_end_to_end_samples: list[float] = []
    graph_end_to_end_samples: list[float] = []
    for _ in range(repeats):
        started = perf_counter()
        eager_runner()
        torch.cuda.synchronize(device)
        eager_end_to_end_samples.append(perf_counter() - started)
        started = perf_counter()
        captured.replay(bindings, synchronize=True)
        graph_end_to_end_samples.append(perf_counter() - started)
    result = CUDAGraphBenchmarkResult(
        repeats,
        eager_launch,
        graph_launch,
        median(eager_end_to_end_samples),
        median(graph_end_to_end_samples),
    )
    report = captured.report
    report.eager_launch_submission_seconds = result.eager_launch_submission_seconds
    report.graph_launch_submission_seconds = result.graph_launch_submission_seconds
    report.eager_end_to_end_seconds = result.eager_end_to_end_seconds
    report.graph_end_to_end_seconds = result.graph_end_to_end_seconds
    report.beneficial = result.beneficial
    return result


def tensor_capture_signature(name: str, tensor: Any) -> TensorCaptureSignature:
    """Describe a tensor without importing an optional backend at module load."""
    shape = tuple(int(item) for item in tensor.shape)
    stride_value = tensor.stride()
    strides = tuple(int(item) for item in stride_value)
    address = int(tensor.data_ptr())
    return TensorCaptureSignature(
        name,
        shape,
        strides,
        str(tensor.dtype),
        str(tensor.device),
        address,
    )


__all__ = [
    "CUDAGraphBenchmarkResult",
    "CUDAGraphCaptureError",
    "CUDAGraphCaptureKey",
    "CUDAGraphCaptureReport",
    "CUDAGraphInvalidated",
    "CUDAGraphPolicy",
    "CapturedExecutionDAG",
    "TensorCaptureSignature",
    "benchmark_cuda_graph_replay",
    "capture_execution_dag",
    "tensor_capture_signature",
]
