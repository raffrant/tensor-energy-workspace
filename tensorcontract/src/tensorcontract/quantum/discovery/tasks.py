"""Scientifically scoped quantum tasks evaluated by classical simulation."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class AccuracyTarget:
    absolute_error: float | None = None
    relative_error: float | None = None
    success_probability: float = 0.95
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        if self.absolute_error is None and self.relative_error is None:
            raise ValueError("at least one error target is required")
        for name, value in (("absolute_error", self.absolute_error), ("relative_error", self.relative_error)):
            if value is not None and value < 0:
                raise ValueError(f"{name} cannot be negative")
        if not 0 < self.success_probability <= 1 or not 0 < self.confidence_level <= 1:
            raise ValueError("probabilities must lie in (0, 1]")

    def accepts(self, error: float, reference: float | complex | None = None) -> bool:
        checks = []
        if self.absolute_error is not None:
            checks.append(error <= self.absolute_error)
        if self.relative_error is not None:
            if reference is None or abs(reference) == 0:
                return False
            checks.append(error / abs(reference) <= self.relative_error)
        return all(checks)


@dataclass(frozen=True)
class QuantumExecutionConfig:
    mode: str = "statevector"
    shots: int | None = None
    seed: int = 12345

    def __post_init__(self) -> None:
        if self.mode not in {"statevector", "shots"}:
            raise ValueError("mode must be statevector or shots")
        if self.mode == "shots" and (self.shots is None or self.shots < 1):
            raise ValueError("finite-shot mode requires positive shots")


@dataclass
class TaskEvaluation:
    task_id: str
    observable_estimate: float | complex | None
    uncertainty: float | None
    task_error: float | None
    meets_accuracy_target: bool | None
    execution_mode: str
    wall_time_seconds: float | None
    shots: int | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClassicalBaselineResult:
    task_id: str
    method: str
    value: float | complex | None
    error: float | None
    wall_time_seconds: float | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reasons: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class QuantumTask(Protocol):
    @property
    def task_id(self) -> str: ...
    def build_problem(self) -> Any: ...
    def evaluate_candidate(self, circuit: Any, *, execution_config: QuantumExecutionConfig) -> TaskEvaluation: ...
    def evaluate_classical_baseline(self) -> ClassicalBaselineResult: ...
    def validate_output(self, result: TaskEvaluation) -> ValidationResult: ...


def _statevector(circuit):
    from qiskit.quantum_info import Statevector

    if circuit.num_clbits or any(instruction.operation.name in {"measure", "reset"} for instruction in circuit.data):
        raise ValueError("statevector task circuits cannot contain measurement or reset")
    return Statevector.from_instruction(circuit)


def _shot_pauli_expectation(state, operator, shots: int, seed: int) -> tuple[complex, float]:
    """Sample every Pauli term independently using exact simulator probabilities."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(seed)
    estimate = 0.0j
    variance = 0.0
    n = state.num_qubits
    for label, coefficient in operator.to_list():
        rotated = QuantumCircuit(n)
        active = []
        # Qiskit labels are big-endian: rightmost character is qubit zero.
        for qubit, pauli in enumerate(reversed(label)):
            if pauli == "X":
                rotated.h(qubit)
                active.append(qubit)
            elif pauli == "Y":
                rotated.sdg(qubit)
                rotated.h(qubit)
                active.append(qubit)
            elif pauli == "Z":
                active.append(qubit)
            elif pauli != "I":
                raise ValueError(f"unsupported Pauli label {pauli}")
        rotated_state = state.evolve(rotated)
        probabilities = rotated_state.probabilities()
        samples = rng.choice(probabilities.size, size=shots, p=probabilities)
        eigenvalues = np.ones(shots)
        for qubit in active:
            eigenvalues *= 1 - 2 * ((samples >> qubit) & 1)
        mean = float(eigenvalues.mean())
        estimate += coefficient * mean
        variance += abs(coefficient) ** 2 * max(0.0, 1.0 - mean**2) / shots
    return estimate, math.sqrt(variance)


class PauliExpectationTask:
    def __init__(self, task_id: str, operator: Any, accuracy_target: AccuracyTarget, *, exact_answer: float | complex | None = None, preparation_circuit: Any | None = None):
        self._task_id = task_id
        self.operator = operator
        self.accuracy_target = accuracy_target
        self.exact_answer = exact_answer
        self.preparation_circuit = preparation_circuit

    @property
    def task_id(self) -> str:
        return self._task_id

    def build_problem(self) -> Any:
        return self.operator

    def evaluate_candidate(self, circuit, *, execution_config: QuantumExecutionConfig) -> TaskEvaluation:
        started = time.perf_counter()
        combined = circuit if self.preparation_circuit is None else self.preparation_circuit.compose(circuit)
        state = _statevector(combined)
        if execution_config.mode == "statevector":
            value = state.expectation_value(self.operator)
            uncertainty = 0.0
            shots = None
        else:
            value, uncertainty = _shot_pauli_expectation(state, self.operator, execution_config.shots or 0, execution_config.seed)
            shots = execution_config.shots
        value = np.real_if_close(value).item()
        error = None if self.exact_answer is None else float(abs(value - self.exact_answer))
        meets = None if error is None else self.accuracy_target.accepts(error, self.exact_answer)
        return TaskEvaluation(
            self.task_id, value, uncertainty, error, meets,
            f"qiskit_{execution_config.mode}_classical_simulation",
            time.perf_counter() - started, shots,
            {"simulated": True, "exact_reference_used": self.exact_answer is not None},
        )

    def evaluate_classical_baseline(self) -> ClassicalBaselineResult:
        return ClassicalBaselineResult(self.task_id, "exact_reference", self.exact_answer, 0.0 if self.exact_answer is not None else None, None, {"simulated": True})

    def validate_output(self, result: TaskEvaluation) -> ValidationResult:
        reasons = []
        if result.task_id != self.task_id:
            reasons.append("task_id mismatch")
        if result.observable_estimate is None:
            reasons.append("missing expectation estimate")
        if result.meets_accuracy_target is False:
            reasons.append("accuracy target not met")
        return ValidationResult(not reasons, reasons, {"same_task_definition": result.task_id == self.task_id})


class TrialStatePreparationTask:
    def __init__(self, task_id: str, n_qubits: int, accuracy_target: AccuracyTarget, *, hamiltonian: Any | None = None, reference_state: Any | None = None, target_particles: int | None = None, determinant_retained_weight: float | None = None):
        self._task_id = task_id
        self.n_qubits = n_qubits
        self.accuracy_target = accuracy_target
        self.hamiltonian = hamiltonian
        self.reference_state = None if reference_state is None else np.asarray(reference_state, dtype=complex).reshape(-1)
        self.target_particles = target_particles
        self.determinant_retained_weight = determinant_retained_weight
        if self.reference_state is not None and self.reference_state.size != 2**n_qubits:
            raise ValueError("reference state size does not match n_qubits")

    @property
    def task_id(self) -> str:
        return self._task_id

    def build_problem(self) -> dict[str, Any]:
        return {"hamiltonian": self.hamiltonian, "target_particles": self.target_particles}

    def evaluate_candidate(self, circuit, *, execution_config: QuantumExecutionConfig) -> TaskEvaluation:
        if execution_config.mode != "statevector":
            raise ValueError("trial preparation metrics currently require statevector simulation")
        started = time.perf_counter()
        state = _statevector(circuit)
        fidelity = None
        if self.reference_state is not None:
            reference = self.reference_state / np.linalg.norm(self.reference_state)
            fidelity = float(abs(np.vdot(reference, state.data)) ** 2)
        energy = None if self.hamiltonian is None else np.real_if_close(state.expectation_value(self.hamiltonian)).item()
        sector_weight = None
        if self.target_particles is not None:
            sector_weight = float(sum(prob for index, prob in enumerate(state.probabilities()) if index.bit_count() == self.target_particles))
        task_error = None if fidelity is None else 1.0 - fidelity
        meets = None if task_error is None else self.accuracy_target.accepts(task_error, 1.0)
        return TaskEvaluation(
            self.task_id, energy, 0.0, task_error, meets,
            "qiskit_statevector_classical_simulation", time.perf_counter() - started, None,
            {
                "simulated": True,
                "fidelity": fidelity,
                "fidelity_simulation_only": fidelity is not None,
                "particle_number_sector_weight": sector_weight,
                "determinant_expansion_retained_weight": self.determinant_retained_weight,
            },
        )

    def evaluate_classical_baseline(self) -> ClassicalBaselineResult:
        value = None
        if self.reference_state is not None and self.hamiltonian is not None:
            from qiskit.quantum_info import Statevector
            value = np.real_if_close(Statevector(self.reference_state).expectation_value(self.hamiltonian)).item()
        return ClassicalBaselineResult(self.task_id, "exact_statevector", value, 0.0 if value is not None else None, None, {"simulated": True})

    def validate_output(self, result: TaskEvaluation) -> ValidationResult:
        reasons = []
        if result.task_id != self.task_id:
            reasons.append("task_id mismatch")
        if result.meets_accuracy_target is False:
            reasons.append("accuracy target not met")
        sector = result.metadata.get("particle_number_sector_weight")
        if self.target_particles is not None and (sector is None or sector < 1.0 - (self.accuracy_target.absolute_error or 0.0)):
            reasons.append("particle-number sector target not met")
        return ValidationResult(not reasons, reasons, {"simulation_only": True})

