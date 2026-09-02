"""Strict Clifford+T accounting and transparent fault-tolerance estimates."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import math
import time
from typing import Any


@dataclass(frozen=True)
class CliffordTTarget:
    basis_gates: tuple[str, ...] = ("id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "cx")
    allow_measure: bool = False
    allow_reset: bool = False
    allow_classical_control: bool = False


@dataclass
class CliffordTResources:
    logical_qubits: int
    ancilla_qubits: int
    total_qubits: int
    total_depth: int
    two_qubit_count: int
    two_qubit_depth: int
    t_count: int
    t_depth: int
    clifford_count: int
    measurement_count: int
    approximation_error_bound: float | None
    decomposition_metadata: dict[str, Any] = field(default_factory=dict)


def circuit_hash(circuit) -> str:
    from qiskit import qpy

    stream = io.BytesIO()
    qpy.dump(circuit, stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def _dependency_depth(circuit, selected: set[str]) -> int:
    """Conservative selected-operation layers propagated across wire dependencies."""
    wire_level = [0] * circuit.num_qubits
    maximum = 0
    for instruction in circuit.data:
        qubits = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        if not qubits:
            continue
        barrier = max(wire_level[index] for index in qubits)
        level = barrier + 1 if instruction.operation.name in selected else barrier
        for index in qubits:
            wire_level[index] = level
        maximum = max(maximum, level)
    return maximum


def analyze_clifford_t_resources(circuit, target: CliffordTTarget = CliffordTTarget()) -> CliffordTResources:
    from qiskit import __version__ as qiskit_version, transpile

    exact_named_decompositions = {"barrier", "ccx", "swap", "cz", "cy", "ch", "sx", "sxdg"}
    for item in circuit.data:
        name = item.operation.name
        if name in target.basis_gates or name in exact_named_decompositions or name in {"measure", "reset"}:
            continue
        # Qiskit 2.5 may silently invoke approximate discrete-basis synthesis
        # during transpile. Strict analysis refuses every unknown operation;
        # it belongs in CliffordTSynthesizer where approximation is explicit.
        raise ValueError(
            f"operation {name!r} has no registered exact strict Clifford+T decomposition"
        )
    if circuit.num_clbits and not target.allow_classical_control and any(getattr(item.operation, "condition", None) is not None for item in circuit.data):
        raise ValueError("classical control is disabled by the Clifford+T target")
    started = time.perf_counter()
    try:
        compiled = transpile(
            circuit,
            basis_gates=list(target.basis_gates),
            optimization_level=0,
            seed_transpiler=0,
        )
    except Exception as error:
        raise ValueError(f"circuit cannot be decomposed into the strict Clifford+T basis: {error}") from error
    allowed = set(target.basis_gates)
    if target.allow_measure:
        allowed.add("measure")
    if target.allow_reset:
        allowed.add("reset")
    unsupported = sorted({item.operation.name for item in compiled.data} - allowed)
    if unsupported:
        raise ValueError(f"unsupported instructions remain after decomposition: {unsupported}")
    if not target.allow_measure and any(item.operation.name == "measure" for item in compiled.data):
        raise ValueError("measurement is disabled by the Clifford+T target")
    if not target.allow_reset and any(item.operation.name == "reset" for item in compiled.data):
        raise ValueError("reset is disabled by the Clifford+T target")
    names = [item.operation.name for item in compiled.data]
    t_count = sum(name in {"t", "tdg"} for name in names)
    two_qubit_count = sum(len(item.qubits) == 2 for item in compiled.data)
    measurement_count = names.count("measure")
    clifford_count = sum(name not in {"id", "t", "tdg", "measure", "reset"} for name in names)
    ancillas = len(getattr(compiled, "ancillas", ()))
    return CliffordTResources(
        logical_qubits=compiled.num_qubits - ancillas,
        ancilla_qubits=ancillas,
        total_qubits=compiled.num_qubits,
        total_depth=compiled.depth() or 0,
        two_qubit_count=two_qubit_count,
        two_qubit_depth=_dependency_depth(compiled, {name for name in names if name and any(item.operation.name == name and len(item.qubits) == 2 for item in compiled.data)}),
        t_count=t_count,
        t_depth=_dependency_depth(compiled, {"t", "tdg"}),
        clifford_count=clifford_count,
        measurement_count=measurement_count,
        approximation_error_bound=None,
        decomposition_metadata={
            "input_circuit_hash": circuit_hash(circuit),
            "compiled_circuit_hash": circuit_hash(compiled),
            "qiskit_version": qiskit_version,
            "basis_gates": list(target.basis_gates),
            "optimization_level": 0,
            "seed_transpiler": 0,
            "compilation_time_seconds": time.perf_counter() - started,
            "compiled_circuit": compiled,
            "ancilla_note": "Only explicit circuit ancilla registers are counted; synthesis-factory ancillas are excluded.",
        },
    )


@dataclass(frozen=True)
class FaultToleranceAssumptions:
    logical_cycle_time_seconds: float
    logical_t_error_rate: float
    target_total_failure_probability: float
    t_factory_throughput_per_cycle: float
    physical_qubits_per_logical_data_qubit: int
    physical_qubits_per_t_factory: int
    t_factories: int
    routing_overhead_factor: float = 1.0

    def __post_init__(self) -> None:
        positive = (
            self.logical_cycle_time_seconds,
            self.t_factory_throughput_per_cycle,
            self.physical_qubits_per_logical_data_qubit,
            self.physical_qubits_per_t_factory,
            self.t_factories,
            self.routing_overhead_factor,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("cycle, throughput, qubit, factory, and routing values must be positive")
        if not 0 <= self.logical_t_error_rate < 1 or not 0 < self.target_total_failure_probability < 1:
            raise ValueError("error and failure probabilities are outside valid ranges")


@dataclass
class FaultTolerantEstimate:
    logical_qubits: int
    t_count: int
    t_depth: int
    factory_limited_cycles: float
    depth_limited_cycles: float
    estimated_cycles: float
    estimated_runtime_seconds: float
    estimated_physical_qubits: int
    assumptions: FaultToleranceAssumptions
    warnings: list[str]


def estimate_fault_tolerant_resources(resources: CliffordTResources, assumptions: FaultToleranceAssumptions) -> FaultTolerantEstimate:
    factory_cycles = resources.t_count / (assumptions.t_factories * assumptions.t_factory_throughput_per_cycle)
    depth_cycles = float(max(resources.total_depth, resources.t_depth))
    cycles = max(factory_cycles, depth_cycles) * assumptions.routing_overhead_factor
    physical_qubits = (
        resources.total_qubits * assumptions.physical_qubits_per_logical_data_qubit
        + assumptions.t_factories * assumptions.physical_qubits_per_t_factory
    )
    warnings = [
        "Configurable screening model only; code distance and routing layout are not inferred.",
        "No physical energy estimate is reported because no hardware power model was supplied.",
    ]
    expected_t_failures = resources.t_count * assumptions.logical_t_error_rate
    if expected_t_failures >= assumptions.target_total_failure_probability:
        warnings.append(
            "N_T * logical_t_error_rate is not small relative to the target total failure probability."
        )
    return FaultTolerantEstimate(
        resources.logical_qubits,
        resources.t_count,
        resources.t_depth,
        float(factory_cycles),
        depth_cycles,
        float(cycles),
        float(cycles * assumptions.logical_cycle_time_seconds),
        int(physical_qubits),
        assumptions,
        warnings,
    )

