"""Stage 19 end-to-end MPS energy benchmark.

The workload is the ground-state energy of a four-site open Heisenberg chain.
An exact statevector is decomposed into an MPS and contracted with the dense
Hamiltonian tensor.  Exact diagonalization supplies the trusted reference.

This is intentionally a benchmark-local workload, not a new algorithm API.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as package_version
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import statistics
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np

from tensorcontract.backend import execute_numpy
from tensorcontract.backends import ExecutionTrace, get_backend, is_backend_available
from tensorcontract.backends.trace import record_validation
from tensorcontract.ir import Index, TensorNetwork, TensorNode
from tensorcontract.kernels import KernelRequest, create_default_kernel_registry
from tensorcontract.liveness import analyze_plan_liveness
from tensorcontract.numerics import NumericalPolicy
from tensorcontract.planner import PlanConstraints, plan_contraction
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicPlannerOptions,
    SymbolicTensor,
    plan_symbolic_contractions,
)


REQUESTED_BACKENDS = (
    "pytorch_einsum",
    "opt_einsum_cotengra",
    "cutensornet",
    "tensorcontract_planned_pytorch",
    "tensorcontract_hybrid",
    "tensorcontract_triton",
)
SCHEMA_NAME = "tensorcontract.stage19_vertical_benchmark"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class BenchmarkConfig:
    """Reproducible timing and numerical configuration."""

    device: str = "auto"
    dtype: str = "complex64"
    warmup: int = 5
    repeats: int = 30
    memory_budget_bytes: int = 64 * 1024
    relative_tolerance: float = 5e-6
    cotengra_repeats: int = 8

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
        if self.dtype not in {"complex64", "complex128"}:
            raise ValueError("dtype must be complex64 or complex128")
        if self.warmup < 0 or self.repeats < 1 or self.cotengra_repeats < 1:
            raise ValueError("warmup must be nonnegative and repeat counts positive")
        if self.memory_budget_bytes < 1 or self.relative_tolerance < 0.0:
            raise ValueError("memory budget must be positive and tolerance nonnegative")


@dataclass
class BackendMeasurement:
    """One explicit backend outcome; unavailable paths are never omitted."""

    backend_id: str
    label: str
    status: str
    device: str | None
    reason: str | None = None
    planning_seconds: float | None = None
    compilation_seconds: float | None = None
    cold_runtime_seconds: float | None = None
    warm_cached_runtime_seconds: float | None = None
    end_to_end_seconds: float | None = None
    peak_memory_bytes: int | None = None
    peak_memory_scope: str | None = None
    bytes_transferred: int | None = None
    transfer_scope: str | None = None
    achieved_bandwidth_bytes_per_second: float | None = None
    bandwidth_scope: str | None = None
    kernel_count: int | None = None
    kernel_count_scope: str | None = None
    observable_estimate: float | None = None
    imaginary_residual: float | None = None
    absolute_error: float | None = None
    relative_error: float | None = None
    meets_accuracy_target: bool | None = None
    energy_joules: float | None = None
    energy_measurement_status: str = "not measured reliably"
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class VerticalWorkload:
    network: TensorNetwork
    symbolic_graph: SymbolicGraph
    bindings: Mapping[str, np.ndarray]
    equation: str
    reference_energy: float
    mps_bond_dimensions: tuple[int, ...]


def _kron_all(operators: list[np.ndarray]) -> np.ndarray:
    value = operators[0]
    for operator in operators[1:]:
        value = np.kron(value, operator)
    return value


def heisenberg_hamiltonian(n_sites: int = 4) -> np.ndarray:
    """Return H=sum_i S_i.S_(i+1) for an open spin-1/2 chain."""
    if n_sites < 2:
        raise ValueError("the Heisenberg workload requires at least two sites")
    identity = np.eye(2, dtype=np.complex128)
    paulis = (
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    )
    hamiltonian = np.zeros((2**n_sites, 2**n_sites), dtype=np.complex128)
    for site in range(n_sites - 1):
        for pauli in paulis:
            operators = [identity] * n_sites
            operators[site] = pauli / 2.0
            operators[site + 1] = pauli / 2.0
            hamiltonian += _kron_all(operators)
    return hamiltonian


def statevector_to_mps(state: np.ndarray, n_sites: int = 4) -> tuple[np.ndarray, ...]:
    """Exact left-canonical SVD decomposition used only to build the workload."""
    vector = np.asarray(state, dtype=np.complex128).reshape(-1)
    if vector.size != 2**n_sites:
        raise ValueError("statevector size does not match the requested site count")
    tensors: list[np.ndarray] = []
    remainder = vector.reshape(1, -1)
    left_bond = 1
    for site in range(n_sites - 1):
        matrix = remainder.reshape(left_bond * 2, -1)
        left, singular_values, right = np.linalg.svd(matrix, full_matrices=False)
        tolerance = np.finfo(np.float64).eps * max(matrix.shape) * singular_values[0]
        rank = int(np.count_nonzero(singular_values > tolerance))
        left = left[:, :rank]
        remainder = singular_values[:rank, None] * right[:rank, :]
        tensor = left.reshape(left_bond, 2, rank)
        tensors.append(tensor[0] if site == 0 else tensor)
        left_bond = rank
    tensors.append(remainder.reshape(left_bond, 2))
    return tuple(tensors)


def _einsum_equation(signatures: tuple[tuple[str, ...], ...]) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    labels = tuple(dict.fromkeys(label for signature in signatures for label in signature))
    if len(labels) > len(alphabet):
        raise ValueError("workload exceeds the portable einsum label count")
    symbols = dict(zip(labels, alphabet))
    return ",".join("".join(symbols[label] for label in item) for item in signatures) + "->"


def build_vertical_workload(dtype: str = "complex64") -> VerticalWorkload:
    """Build the MPS-bra/Hamiltonian/MPS-ket scalar tensor network."""
    target_dtype = np.dtype(dtype)
    hamiltonian = heisenberg_hamiltonian(4)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    reference_energy = float(eigenvalues[0])
    mps = statevector_to_mps(eigenvectors[:, 0], 4)

    bindings: dict[str, np.ndarray] = {}
    signatures: dict[str, tuple[str, ...]] = {}
    ket_bonds = tuple(f"k{site}" for site in range(3))
    bra_bonds = tuple(f"b{site}" for site in range(3))
    physical_ket = tuple(f"p{site}" for site in range(4))
    physical_bra = tuple(f"q{site}" for site in range(4))
    for site, tensor in enumerate(mps):
        if site == 0:
            ket_indices = (physical_ket[site], ket_bonds[site])
            bra_indices = (physical_bra[site], bra_bonds[site])
        elif site == 3:
            ket_indices = (ket_bonds[site - 1], physical_ket[site])
            bra_indices = (bra_bonds[site - 1], physical_bra[site])
        else:
            ket_indices = (ket_bonds[site - 1], physical_ket[site], ket_bonds[site])
            bra_indices = (bra_bonds[site - 1], physical_bra[site], bra_bonds[site])
        bindings[f"ket_{site}"] = np.asarray(tensor, dtype=target_dtype)
        signatures[f"ket_{site}"] = ket_indices
        bindings[f"bra_{site}"] = np.asarray(tensor.conj(), dtype=target_dtype)
        signatures[f"bra_{site}"] = bra_indices

    bindings["hamiltonian"] = np.asarray(
        hamiltonian.reshape((2,) * 8), dtype=target_dtype
    )
    signatures["hamiltonian"] = physical_bra + physical_ket

    dimensions: dict[str, int] = {}
    for name, signature in signatures.items():
        for label, extent in zip(signature, bindings[name].shape):
            if label in dimensions and dimensions[label] != extent:
                raise ValueError(f"inconsistent extent for index {label}")
            dimensions[label] = int(extent)

    network = TensorNetwork(
        open_indices=(),
        metadata={
            "workload": "four-site-open-heisenberg-mps-energy",
            "scientific_output": "ground-state energy expectation",
            "reference_method": "exact dense diagonalization",
        },
    )
    symbolic = SymbolicGraph(metadata=dict(network.metadata))
    for label, extent in dimensions.items():
        network.add_index(Index(label, extent))
        symbolic.add_index(SymbolicIndex(label, extent, IndexRole.CONTRACTED))
    for name, value in bindings.items():
        network.add_node(TensorNode(name, signatures[name], data=value))
        symbolic.add_tensor(SymbolicTensor(name, signatures[name], value.shape))
    symbolic.add_operation(
        ContractionNode("energy", tuple(bindings), (), {"observable": "energy"})
    )
    equation = _einsum_equation(tuple(signatures.values()))
    return VerticalWorkload(
        network,
        symbolic,
        bindings,
        equation,
        reference_energy,
        tuple(int(tensor.shape[-1]) for tensor in mps[:-1]),
    )


def _synchronize(device: str) -> None:
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def _measure(
    call: Callable[[], Any], *, device: str, warmup: int, repeats: int
) -> tuple[Any, float, float]:
    started = perf_counter()
    value = call()
    _synchronize(device)
    cold = perf_counter() - started
    for _ in range(warmup):
        call()
    _synchronize(device)
    samples: list[float] = []
    for _ in range(repeats):
        started = perf_counter()
        value = call()
        _synchronize(device)
        samples.append(perf_counter() - started)
    return value, cold, statistics.median(samples)


def _as_complex(value: Any) -> complex:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return complex(np.asarray(value).reshape(()).item())


def _errors(value: Any, reference: float) -> tuple[float, float, float, float]:
    scalar = _as_complex(value)
    absolute = abs(scalar - reference)
    relative = absolute / max(abs(reference), np.finfo(float).tiny)
    return float(scalar.real), float(abs(scalar.imag)), float(absolute), float(relative)


def _unavailable(backend_id: str, label: str, reason: str, device: str | None) -> BackendMeasurement:
    return BackendMeasurement(backend_id, label, "unavailable", device, reason=reason)


def _unsupported(backend_id: str, label: str, reason: str, device: str | None) -> BackendMeasurement:
    return BackendMeasurement(backend_id, label, "unsupported", device, reason=reason)


def _failed(backend_id: str, label: str, error: Exception, device: str | None) -> BackendMeasurement:
    return BackendMeasurement(
        backend_id,
        label,
        "failed",
        device,
        reason=f"{type(error).__name__}: {error}",
    )


def _finish_measurement(
    measurement: BackendMeasurement,
    value: Any,
    reference: float,
    *,
    traffic_bytes: int | None,
    relative_tolerance: float,
) -> BackendMeasurement:
    real, imaginary, absolute, relative = _errors(value, reference)
    measurement.observable_estimate = real
    measurement.imaginary_residual = imaginary
    measurement.absolute_error = absolute
    measurement.relative_error = relative
    measurement.meets_accuracy_target = relative <= relative_tolerance
    if traffic_bytes is not None and measurement.warm_cached_runtime_seconds:
        measurement.achieved_bandwidth_bytes_per_second = (
            traffic_bytes / measurement.warm_cached_runtime_seconds
        )
        measurement.bandwidth_scope = (
            "derived from analytical tensor traffic divided by measured warm time; "
            "not a hardware-counter DRAM measurement"
        )
    return measurement


def _torch_peak(call: Callable[[], Any], device: str) -> tuple[Any, int | None]:
    import torch

    if device != "cuda":
        return call(), None
    torch.cuda.synchronize()
    baseline = int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    value = call()
    torch.cuda.synchronize()
    peak = max(0, int(torch.cuda.max_memory_allocated()) - baseline)
    return value, peak


def _select_device(configured: str) -> tuple[str, str | None]:
    if find_spec("torch") is None:
        if configured == "cuda":
            raise RuntimeError("CUDA was required but PyTorch is not installed")
        return "cpu", "PyTorch is not installed; only the NumPy path can execute"
    import torch

    available = bool(torch.cuda.is_available())
    if configured == "cuda" and not available:
        raise RuntimeError("CUDA was required but torch.cuda.is_available() is false")
    if configured == "cpu":
        return "cpu", "CPU was explicitly requested"
    if available:
        return "cuda", None
    return "cpu", "CUDA unavailable; reproducible CPU fallback selected"


def _measure_numpy(
    workload: VerticalWorkload,
    plan: Any,
    planning_seconds: float,
    config: BenchmarkConfig,
) -> BackendMeasurement:
    call = lambda: execute_numpy(workload.network, plan)
    value, cold, warm = _measure(call, device="cpu", warmup=config.warmup, repeats=config.repeats)
    started = perf_counter()
    end_value = call()
    end_to_end = planning_seconds + perf_counter() - started
    row = BackendMeasurement(
        "tensorcontract_numpy",
        "TensorContract planned NumPy",
        "measured",
        "cpu",
        planning_seconds=planning_seconds,
        compilation_seconds=0.0,
        cold_runtime_seconds=cold,
        warm_cached_runtime_seconds=warm,
        end_to_end_seconds=end_to_end,
        peak_memory_bytes=None,
        peak_memory_scope="unavailable: NumPy backend has no native peak-memory telemetry",
        bytes_transferred=0,
        transfer_scope="CPU-resident inputs and output",
        kernel_count=plan.kernel_count * max(1, int(np.prod([d for _, d in plan.slicing_dimensions]))),
        kernel_count_scope="analytical pairwise contractions including exact slices",
        metadata={"slicing_indices": list(plan.slicing_indices)},
    )
    return _finish_measurement(
        row,
        end_value if end_value is not None else value,
        workload.reference_energy,
        traffic_bytes=plan.estimated_bytes_moved,
        relative_tolerance=config.relative_tolerance,
    )


def _torch_bindings(workload: VerticalWorkload, device: str) -> dict[str, Any]:
    import torch

    return {
        name: torch.as_tensor(value).to(device=device)
        for name, value in workload.bindings.items()
    }


def _measure_pytorch_einsum(
    workload: VerticalWorkload,
    device: str,
    config: BenchmarkConfig,
    minimum_traffic: int,
) -> BackendMeasurement:
    if find_spec("torch") is None:
        return _unavailable("pytorch_einsum", "PyTorch einsum", "PyTorch is not installed", device)
    try:
        import torch

        resident = _torch_bindings(workload, device)
        operands = tuple(resident)
        call = lambda: torch.einsum(workload.equation, *(resident[name] for name in operands))
        value, cold, warm = _measure(call, device=device, warmup=config.warmup, repeats=config.repeats)
        transfer = sum(value.nbytes for value in workload.bindings.values()) + np.dtype(config.dtype).itemsize

        def end_to_end_call() -> Any:
            local = _torch_bindings(workload, device)
            result = torch.einsum(workload.equation, *(local[name] for name in operands))
            return result.detach().cpu()

        started = perf_counter()
        end_value, peak = _torch_peak(end_to_end_call, device)
        _synchronize(device)
        end_to_end = perf_counter() - started
        row = BackendMeasurement(
            "pytorch_einsum",
            "PyTorch einsum",
            "measured",
            device,
            planning_seconds=0.0,
            compilation_seconds=0.0,
            cold_runtime_seconds=cold,
            warm_cached_runtime_seconds=warm,
            end_to_end_seconds=end_to_end,
            peak_memory_bytes=peak,
            peak_memory_scope=(
                "PyTorch peak allocated CUDA bytes above resident baseline"
                if peak is not None
                else "unavailable on CPU"
            ),
            bytes_transferred=transfer if device == "cuda" else 0,
            transfer_scope="explicit host-to-device inputs plus scalar device-to-host output" if device == "cuda" else "CPU-resident",
            kernel_count=None,
            kernel_count_scope="not exposed by torch.einsum; not guessed",
        )
        return _finish_measurement(
            row,
            end_value if end_value is not None else value,
            workload.reference_energy,
            traffic_bytes=minimum_traffic,
            relative_tolerance=config.relative_tolerance,
        )
    except Exception as error:
        return _failed("pytorch_einsum", "PyTorch einsum", error, device)


def _measure_opt_einsum(
    workload: VerticalWorkload,
    device: str,
    config: BenchmarkConfig,
    minimum_traffic: int,
) -> BackendMeasurement:
    if find_spec("opt_einsum") is None:
        return _unavailable("opt_einsum_cotengra", "opt_einsum + cotengra", "opt_einsum is not installed; install tensorcontract[planning]", device)
    if find_spec("cotengra") is None:
        return _unavailable("opt_einsum_cotengra", "opt_einsum + cotengra", "cotengra is not installed; install tensorcontract[planning]", device)
    if find_spec("torch") is None:
        return _unavailable("opt_einsum_cotengra", "opt_einsum + cotengra", "PyTorch is not installed for the common execution device", device)
    try:
        import cotengra as ctg
        import opt_einsum as oe

        resident = _torch_bindings(workload, device)
        operands = tuple(resident)
        optimizer = ctg.HyperOptimizer(
            methods=["greedy"],
            max_repeats=config.cotengra_repeats,
            parallel=False,
            progbar=False,
        )
        started = perf_counter()
        expression = oe.contract_expression(
            workload.equation,
            *(tuple(workload.bindings[name].shape) for name in operands),
            optimize=optimizer,
        )
        planning = perf_counter() - started
        call = lambda: expression(*(resident[name] for name in operands), backend="torch")
        value, cold, warm = _measure(call, device=device, warmup=config.warmup, repeats=config.repeats)

        started = perf_counter()
        local = _torch_bindings(workload, device)
        end_value, peak = _torch_peak(
            lambda: expression(*(local[name] for name in operands), backend="torch"), device
        )
        _synchronize(device)
        end_to_end = planning + perf_counter() - started
        row = BackendMeasurement(
            "opt_einsum_cotengra",
            "opt_einsum + cotengra",
            "measured",
            device,
            planning_seconds=planning,
            compilation_seconds=0.0,
            cold_runtime_seconds=cold,
            warm_cached_runtime_seconds=warm,
            end_to_end_seconds=end_to_end,
            peak_memory_bytes=peak,
            peak_memory_scope="PyTorch peak allocated CUDA bytes above resident baseline" if peak is not None else "unavailable on CPU",
            bytes_transferred=(sum(value.nbytes for value in workload.bindings.values()) + np.dtype(config.dtype).itemsize) if device == "cuda" else 0,
            transfer_scope="explicit host/device payload" if device == "cuda" else "CPU-resident",
            kernel_count=len(expression.contraction_list),
            kernel_count_scope="pair contractions in opt_einsum expression; framework-internal kernels not counted",
            metadata={"optimizer": "cotengra.HyperOptimizer(methods=['greedy'])"},
        )
        return _finish_measurement(
            row,
            end_value if end_value is not None else value,
            workload.reference_energy,
            traffic_bytes=minimum_traffic,
            relative_tolerance=config.relative_tolerance,
        )
    except Exception as error:
        return _failed("opt_einsum_cotengra", "opt_einsum + cotengra", error, device)


def _kernel_decisions(plan: Any, device: str, config: BenchmarkConfig) -> list[dict[str, Any]]:
    registry = create_default_kernel_registry()
    policy = NumericalPolicy(
        storage_dtype=config.dtype,
        accumulation_dtype=config.dtype,
        maximum_relative_error=config.relative_tolerance,
        maximum_observable_error=config.relative_tolerance,
        deterministic=False,
        allow_tf32=False,
    )
    decisions: list[dict[str, Any]] = []
    available = ("torch",) if device == "cuda" else ("numpy", "torch")
    for step in plan.steps:
        operation = plan.graph.operations[step.name]
        request = KernelRequest(
            operation="contraction",
            dtype=config.dtype,
            input_shapes=tuple(plan.graph.value_shape(name) for name in operation.inputs),
            output_shape=plan.graph.value_shape(step.name),
            layouts=tuple("contiguous" for _ in operation.inputs),
            device_type=device,
            live_memory_bytes=plan.cost.peak_memory_bytes,
            memory_budget_bytes=config.memory_budget_bytes,
            numerical_policy=policy,
            available_backends=available,
            backend_preference=("torch", "numpy"),
            metadata={"tf32_enabled": False, "source_operation": step.name},
        )
        selection = registry.select(request)
        decisions.append(
            {
                "operation": step.name,
                "candidate": selection.candidate.candidate_id,
                "reason": selection.reason,
            }
        )
    return decisions


def _measure_planned_torch(
    workload: VerticalWorkload,
    plan: Any,
    planning_seconds: float,
    concrete_plan: Any,
    device: str,
    config: BenchmarkConfig,
) -> tuple[BackendMeasurement, dict[str, Any] | None]:
    if find_spec("torch") is None:
        return _unavailable("tensorcontract_planned_pytorch", "TensorContract planned PyTorch", "PyTorch is not installed", device), None
    if concrete_plan.slicing_indices:
        return _unsupported(
            "tensorcontract_planned_pytorch",
            "TensorContract planned PyTorch",
            "the concrete planner selected exact slicing, but the symbolic PyTorch executor does not yet execute sliced plans",
            device,
        ), None
    try:
        import torch

        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            resident = _torch_bindings(workload, device)
            backend = get_backend("torch", device=device)
            decisions = _kernel_decisions(plan, device, config)
            call = lambda: backend.execute(plan.graph, resident)
            value, cold, warm = _measure(call, device=device, warmup=config.warmup, repeats=config.repeats)

            def end_to_end_call() -> Any:
                local = _torch_bindings(workload, device)
                return backend.execute(plan.graph, local).detach().cpu()

            started = perf_counter()
            end_value, peak = _torch_peak(end_to_end_call, device)
            _synchronize(device)
            end_to_end = planning_seconds + perf_counter() - started
            trace = ExecutionTrace.start(
                backend.name,
                plan=plan,
                metadata={"benchmark": SCHEMA_NAME, "timing_includes_trace": False},
            )
            traced_value = backend.execute(plan.graph, resident, trace=trace)
            record_validation(
                trace,
                traced_value,
                np.asarray(workload.reference_energy),
                reference_name="exact dense diagonalization",
                relative_tolerance=config.relative_tolerance,
                absolute_tolerance=config.relative_tolerance,
            )
            trace.finish()
            transfer = sum(value.nbytes for value in workload.bindings.values()) + np.dtype(config.dtype).itemsize
            row = BackendMeasurement(
                "tensorcontract_planned_pytorch",
                "TensorContract planned PyTorch",
                "measured",
                device,
                planning_seconds=planning_seconds,
                compilation_seconds=0.0,
                cold_runtime_seconds=cold,
                warm_cached_runtime_seconds=warm,
                end_to_end_seconds=end_to_end,
                peak_memory_bytes=peak,
                peak_memory_scope="PyTorch peak allocated CUDA bytes above resident baseline" if peak is not None else "unavailable on CPU",
                bytes_transferred=transfer if device == "cuda" else 0,
                transfer_scope="explicit host/device payload" if device == "cuda" else "CPU-resident",
                kernel_count=plan.cost.kernel_count,
                kernel_count_scope="TensorContract analytical plan operations; not profiler kernel launches",
                metadata={"kernel_decisions": decisions, "tf32_enabled": False},
            )
            return _finish_measurement(
                row,
                end_value if end_value is not None else value,
                workload.reference_energy,
                traffic_bytes=(
                    plan.cost.total_input_bytes_read
                    + plan.cost.total_output_bytes_written
                ),
                relative_tolerance=config.relative_tolerance,
            ), trace.to_dict()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    except Exception as error:
        return _failed("tensorcontract_planned_pytorch", "TensorContract planned PyTorch", error, device), None


def _measure_cutensornet(
    workload: VerticalWorkload,
    device: str,
    config: BenchmarkConfig,
    minimum_traffic: int,
) -> BackendMeasurement:
    if device != "cuda":
        return _unavailable("cutensornet", "cuTensorNet", "cuTensorNet requires a CUDA execution device", device)
    if not is_backend_available("cutensornet"):
        return _unavailable("cutensornet", "cuTensorNet", "cuQuantum is not installed; install tensorcontract[cutensornet]", device)
    try:
        resident = _torch_bindings(workload, device)
        backend = get_backend("cutensornet", memory_limit=config.memory_budget_bytes, blocking=True)
        call = lambda: backend.execute(workload.symbolic_graph, resident)
        value, cold, warm = _measure(call, device=device, warmup=config.warmup, repeats=config.repeats)
        started = perf_counter()
        local = _torch_bindings(workload, device)
        end_value, peak = _torch_peak(lambda: backend.execute(workload.symbolic_graph, local), device)
        _synchronize(device)
        end_to_end = perf_counter() - started
        reports = {name: report.to_dict() for name, report in backend.optimizer_reports.items()}
        row = BackendMeasurement(
            "cutensornet",
            "cuTensorNet",
            "measured",
            device,
            reason="planning/compilation cannot be separated through the current high-level cuquantum.contract adapter",
            planning_seconds=None,
            compilation_seconds=None,
            cold_runtime_seconds=cold,
            warm_cached_runtime_seconds=warm,
            end_to_end_seconds=end_to_end,
            peak_memory_bytes=peak,
            peak_memory_scope="PyTorch allocator peak only; cuTensorNet workspace is not exposed by the high-level adapter",
            bytes_transferred=sum(value.nbytes for value in workload.bindings.values()) + np.dtype(config.dtype).itemsize,
            transfer_scope="explicit host/device payload; internal workspace traffic unavailable",
            kernel_count=None,
            kernel_count_scope="cuTensorNet internal kernel count is not exposed; not guessed",
            metadata={"optimizer_reports": reports},
        )
        return _finish_measurement(
            row,
            end_value if end_value is not None else value,
            workload.reference_energy,
            traffic_bytes=minimum_traffic,
            relative_tolerance=config.relative_tolerance,
        )
    except Exception as error:
        return _failed("cutensornet", "cuTensorNet", error, device)


def _conclusions(
    rows: list[BackendMeasurement], device: str, relative_tolerance: float
) -> list[str]:
    conclusions: list[str] = []
    valid = [
        row for row in rows
        if row.status == "measured"
        and row.device == device
        and row.warm_cached_runtime_seconds is not None
        and row.meets_accuracy_target is True
    ]
    if valid:
        fastest = min(valid, key=lambda row: row.warm_cached_runtime_seconds or float("inf"))
        conclusions.append(
            f"Fastest measured warm path on {device}: {fastest.label}. This is a local result for one fixed workload."
        )
    direct = next((row for row in rows if row.backend_id == "pytorch_einsum" and row.status == "measured"), None)
    planned = next((row for row in rows if row.backend_id == "tensorcontract_planned_pytorch" and row.status == "measured"), None)
    if (
        direct
        and planned
        and direct.meets_accuracy_target is True
        and planned.meets_accuracy_target is True
        and direct.warm_cached_runtime_seconds
        and planned.warm_cached_runtime_seconds
    ):
        ratio = planned.warm_cached_runtime_seconds / direct.warm_cached_runtime_seconds
        if ratio < 0.95:
            verdict = "wins"
        elif ratio > 1.05:
            verdict = "loses"
        else:
            verdict = "is inconclusive (within 5%)"
        conclusions.append(f"TensorContract planned PyTorch {verdict} versus direct PyTorch einsum; warm-time ratio={ratio:.3f}.")
    else:
        conclusions.append(
            "TensorContract versus direct PyTorch is inconclusive because one or "
            f"both paths were unavailable or failed the common {relative_tolerance:.3e} "
            "relative-error target."
        )
    unavailable = [row.label for row in rows if row.status != "measured"]
    if unavailable:
        conclusions.append("Not measured: " + ", ".join(unavailable) + ". See each row's status and reason.")
    conclusions.append("Energy was not reported because this short benchmark has no configured reliable hardware energy counter measurement.")
    return conclusions


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    """Run the full vertical slice and return a JSON-safe report."""
    workload_started = perf_counter()
    workload = build_vertical_workload(config.dtype)
    workload_construction_seconds = perf_counter() - workload_started
    device, device_note = _select_device(config.device)

    started = perf_counter()
    concrete_result = plan_contraction(
        workload.network,
        PlanConstraints(
            precision_bytes=np.dtype(config.dtype).itemsize,
            memory_budget_bytes=config.memory_budget_bytes,
        ),
    )
    concrete_planning_seconds = perf_counter() - started
    concrete_plan = concrete_result.selected
    liveness = analyze_plan_liveness(concrete_plan)

    policy = NumericalPolicy(
        storage_dtype=config.dtype,
        accumulation_dtype=config.dtype,
        maximum_relative_error=config.relative_tolerance,
        maximum_observable_error=config.relative_tolerance,
        deterministic=False,
        allow_tf32=False,
    )
    started = perf_counter()
    symbolic_plan = plan_symbolic_contractions(
        workload.symbolic_graph,
        SymbolicPlannerOptions(
            precision_bytes=np.dtype(config.dtype).itemsize,
            numerical_policy=policy,
        ),
    )
    symbolic_planning_seconds = perf_counter() - started
    minimum_traffic = sum(value.nbytes for value in workload.bindings.values()) + np.dtype(config.dtype).itemsize

    rows: list[BackendMeasurement] = []
    rows.append(_measure_numpy(workload, concrete_plan, concrete_planning_seconds, config))
    rows.append(_measure_pytorch_einsum(workload, device, config, minimum_traffic))
    rows.append(_measure_opt_einsum(workload, device, config, minimum_traffic))
    rows.append(_measure_cutensornet(workload, device, config, minimum_traffic))
    planned_row, trace = _measure_planned_torch(
        workload,
        symbolic_plan,
        symbolic_planning_seconds,
        concrete_plan,
        device,
        config,
    )
    rows.append(planned_row)
    rows.append(
        _unavailable(
            "tensorcontract_hybrid",
            "TensorContract hybrid backend",
            "the repository has no registered hybrid backend; no substitute was used",
            device,
        )
    )
    if not is_backend_available("triton"):
        rows.append(_unavailable("tensorcontract_triton", "TensorContract Triton", "Triton is not installed; install tensorcontract[triton]", device))
    else:
        rows.append(
            _unsupported(
                "tensorcontract_triton",
                "TensorContract Triton",
                "the existing custom Triton kernel supports canonical real batched matmul only; this complex MPS contraction is outside its measured compatibility set",
                device,
            )
        )

    by_id = {row.backend_id: row for row in rows}
    missing = set(REQUESTED_BACKENDS) - by_id.keys()
    if missing:
        raise RuntimeError(f"benchmark omitted required backend rows: {sorted(missing)}")
    # ``optimal`` path search is exponential in operand count and is not part
    # of this validation.  Greedy still contracts the same exact expression;
    # dense diagonalization remains the independent trusted reference.
    exact_contraction = np.einsum(
        workload.equation, *workload.bindings.values(), optimize="greedy"
    )
    exact_contraction_error = abs(_as_complex(exact_contraction) - workload.reference_energy)
    return {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "selected_device": device,
            "device_note": device_note,
            "numpy": np.__version__,
            "torch": _optional_version("torch"),
            "opt_einsum": _optional_version("opt_einsum"),
            "cotengra": _optional_version("cotengra"),
            "cuquantum": _optional_version("cuquantum"),
            "triton": _optional_version("triton"),
        },
        "configuration": asdict(config),
        "task": {
            "task_id": "four-site-open-heisenberg-mps-energy",
            "description": "<MPS|H|MPS> for the exact four-site open Heisenberg ground state",
            "n_sites": 4,
            "mps_bond_dimensions": list(workload.mps_bond_dimensions),
            "tensor_count": len(workload.bindings),
            "einsum_equation": workload.equation,
            "observable": "ground-state energy in units where exchange J=1",
            "reference_method": "numpy.linalg.eigh dense exact diagonalization",
            "reference_energy": workload.reference_energy,
            "direct_contraction_absolute_error": float(exact_contraction_error),
            "workload_construction_seconds": workload_construction_seconds,
        },
        "planning": {
            "concrete_planning_seconds": concrete_planning_seconds,
            "symbolic_planning_seconds": symbolic_planning_seconds,
            "memory_budget_bytes": config.memory_budget_bytes,
            "peak_memory_before_slicing_bytes": concrete_plan.estimated_peak_memory_before_slicing,
            "selected_slicing_indices": list(concrete_plan.slicing_indices),
            "peak_memory_after_slicing_bytes": concrete_plan.estimated_peak_memory_after_slicing,
            "slicing_reason": concrete_plan.slicing_reason,
            "liveness_peak_bytes": liveness.estimated_peak_live_memory_bytes,
            "symbolic_estimated_flops": symbolic_plan.cost.total_flops,
            "symbolic_estimated_traffic_bytes": symbolic_plan.cost.total_input_bytes_read + symbolic_plan.cost.total_output_bytes_written,
            "symbolic_kernel_count": symbolic_plan.cost.kernel_count,
            "estimates_note": "planner memory, FLOPs, traffic, bandwidth, and kernel counts are estimates unless a row explicitly states measured",
        },
        "measurements": [asdict(row) for row in rows],
        "conclusions": _conclusions(rows, device, config.relative_tolerance),
        "execution_trace": trace,
        "limitations": [
            "The dense Hamiltonian tensor and exact reference are suitable only for small-system validation.",
            "The workload is too small to establish general GPU throughput or scaling.",
            "Derived bandwidth uses analytical tensor traffic, not a GPU hardware counter.",
            "PyTorch peak memory excludes allocations outside its caching allocator; cuTensorNet workspace is not exposed.",
            "Framework-internal kernel launch counts are unavailable unless explicitly reported; they are not guessed.",
            "No performance conclusion is portable across devices, software versions, power states, or thermal states.",
        ],
    }


def _optional_version(module_name: str) -> str | None:
    if find_spec(module_name) is None:
        return None
    distribution = {
        "opt_einsum": "opt-einsum",
        "cuquantum": "cuquantum-python-cu12",
    }.get(module_name, module_name)
    try:
        return package_version(distribution)
    except PackageNotFoundError:
        return "installed-version-unavailable"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the stable JSON report as a human-readable comparison."""
    task = report["task"]
    planning = report["planning"]
    lines = [
        "# TensorContract Stage 19 vertical benchmark",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "## Task",
        "",
        str(task["description"]),
        "",
        f"Exact reference energy: `{task['reference_energy']:.12f}`. "
        f"MPS bond dimensions: `{task['mps_bond_dimensions']}`. "
        f"Execution device: `{report['environment']['selected_device']}`.",
        "",
        "## Planning and memory",
        "",
        f"- Concrete planning: `{planning['concrete_planning_seconds'] * 1e3:.6f} ms`",
        f"- Symbolic planning: `{planning['symbolic_planning_seconds'] * 1e3:.6f} ms`",
        f"- Memory budget: `{planning['memory_budget_bytes']} bytes`",
        f"- Estimated peak before slicing: `{planning['peak_memory_before_slicing_bytes']} bytes`",
        f"- Sliced indices: `{planning['selected_slicing_indices']}`",
        f"- Estimated peak after slicing: `{planning['peak_memory_after_slicing_bytes']} bytes`",
        f"- Decision: {planning['slicing_reason']}",
        "",
        "Estimated values are planning signals; measured values are labeled separately.",
        "",
        "## Backend comparison",
        "",
        "| Backend | Status | Device | Plan ms | Compile ms | Cold ms | Warm ms | E2E ms | Peak bytes | Transfer bytes | Effective GB/s | Kernels | Relative error | Accurate | Reason |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in report["measurements"]:
        lines.append(
            "| " + " | ".join(
                [
                    str(row["label"]),
                    str(row["status"]),
                    str(row["device"] or "—"),
                    _milliseconds(row["planning_seconds"]),
                    _milliseconds(row["compilation_seconds"]),
                    _milliseconds(row["cold_runtime_seconds"]),
                    _milliseconds(row["warm_cached_runtime_seconds"]),
                    _milliseconds(row["end_to_end_seconds"]),
                    _number(row["peak_memory_bytes"]),
                    _number(row["bytes_transferred"]),
                    _bandwidth(row["achieved_bandwidth_bytes_per_second"]),
                    _number(row["kernel_count"]),
                    _scientific(row["relative_error"]),
                    "—" if row["meets_accuracy_target"] is None else str(row["meets_accuracy_target"]),
                    str(row["reason"] or "—").replace("|", "\\|"),
                ]
            ) + " |"
        )
    lines.extend(["", "## Result", ""])
    lines.extend(f"- {item}" for item in report["conclusions"])
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def _milliseconds(value: float | None) -> str:
    return "—" if value is None else f"{value * 1e3:.6f}"


def _number(value: int | None) -> str:
    return "—" if value is None else str(value)


def _bandwidth(value: float | None) -> str:
    return "—" if value is None else f"{value / 1e9:.6f}"


def _scientific(value: float | None) -> str:
    return "—" if value is None else f"{value:.3e}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("complex64", "complex128"), default="complex64")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--memory-budget-bytes", type=int, default=64 * 1024)
    parser.add_argument("--relative-tolerance", type=float, default=5e-6)
    parser.add_argument("--cotengra-repeats", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/stage19"))
    arguments = parser.parse_args()
    report = run_benchmark(
        BenchmarkConfig(
            device=arguments.device,
            dtype=arguments.dtype,
            warmup=arguments.warmup,
            repeats=arguments.repeats,
            memory_budget_bytes=arguments.memory_budget_bytes,
            relative_tolerance=arguments.relative_tolerance,
            cotengra_repeats=arguments.cotengra_repeats,
        )
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = arguments.output_dir / "report.json"
    markdown_path = arguments.output_dir / "report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")


if __name__ == "__main__":
    main()
