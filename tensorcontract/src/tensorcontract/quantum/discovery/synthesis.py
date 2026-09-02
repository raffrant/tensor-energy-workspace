"""Approximate Clifford+T synthesis contracts and Qiskit baseline."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .resources import CliffordTResources, CliffordTTarget, analyze_clifford_t_resources


@dataclass(frozen=True)
class SynthesisBudget:
    max_approximation_error: float
    max_t_count: int | None = None
    max_t_depth: int | None = None
    max_total_depth: int | None = None
    max_ancilla_qubits: int | None = None

    def __post_init__(self) -> None:
        if self.max_approximation_error < 0:
            raise ValueError("max_approximation_error cannot be negative")
        for name in ("max_t_count", "max_t_depth", "max_total_depth", "max_ancilla_qubits"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} cannot be negative")


@dataclass
class SynthesisResult:
    circuit: Any
    resources: CliffordTResources
    approximation_error_bound: float | None
    feasible: bool
    rejection_reasons: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class CliffordTSynthesizer(Protocol):
    def synthesize(self, circuit: Any, budget: SynthesisBudget, target: CliffordTTarget) -> SynthesisResult: ...


def _phase_insensitive_operator_distance(original, compiled) -> float:
    from qiskit.quantum_info import Operator

    left = Operator(original).data
    right = Operator(compiled).data
    overlap = np.trace(left.conj().T @ right)
    phase = 1.0 if abs(overlap) == 0 else overlap / abs(overlap)
    return float(np.linalg.norm(left - np.conjugate(phase) * right, ord=2))


def _budget_reasons(resources: CliffordTResources, budget: SynthesisBudget) -> list[str]:
    reasons = []
    for field_name, maximum in (
        ("t_count", budget.max_t_count),
        ("t_depth", budget.max_t_depth),
        ("total_depth", budget.max_total_depth),
        ("ancilla_qubits", budget.max_ancilla_qubits),
    ):
        if maximum is not None and getattr(resources, field_name) > maximum:
            reasons.append(f"{field_name} exceeds budget ({getattr(resources, field_name)} > {maximum})")
    return reasons


class QiskitCliffordTSynthesizer:
    """Baseline using exact transpilation or Qiskit Solovay--Kitaev.

    Qiskit 2.5 does not expose a reliable circuit-level analytical error bound
    for this pass. Approximate results are therefore returned with a numerical
    small-system validation distance but are infeasible for certified budget
    comparisons.
    """

    def __init__(self, *, solovay_kitaev_recursion_degree: int = 1, validation_max_qubits: int = 4):
        if solovay_kitaev_recursion_degree < 1 or validation_max_qubits < 1:
            raise ValueError("synthesis recursion and validation width must be positive")
        self.recursion_degree = solovay_kitaev_recursion_degree
        self.validation_max_qubits = validation_max_qubits

    def synthesize(self, circuit, budget: SynthesisBudget, target: CliffordTTarget = CliffordTTarget()) -> SynthesisResult:
        approximate = False
        numerical_distance = None
        policy = "exact_qiskit_basis_translation"
        try:
            resources = analyze_clifford_t_resources(circuit, target)
            compiled = resources.decomposition_metadata["compiled_circuit"]
            bound: float | None = 0.0
        except ValueError:
            from qiskit import transpile
            from qiskit.transpiler import PassManager
            from qiskit.transpiler.passes import SolovayKitaev

            approximate = True
            policy = f"qiskit_solovay_kitaev_recursion_{self.recursion_degree}"
            try:
                # First perform exact structural decomposition to CX plus
                # arbitrary one-qubit gates. Solovay--Kitaev then handles only
                # the explicitly approximate one-qubit stage.
                one_qubit_basis = transpile(
                    circuit, basis_gates=["u", "cx"], optimization_level=0,
                    seed_transpiler=0,
                )
                candidate = PassManager([
                    SolovayKitaev(recursion_degree=self.recursion_degree)
                ]).run(one_qubit_basis)
                resources = analyze_clifford_t_resources(candidate, target)
                compiled = resources.decomposition_metadata["compiled_circuit"]
            except Exception as error:
                # A structurally valid placeholder makes rejection inspectable.
                from qiskit import QuantumCircuit
                placeholder = QuantumCircuit(circuit.num_qubits)
                resources = analyze_clifford_t_resources(placeholder, target)
                return SynthesisResult(
                    placeholder, resources, None, False,
                    [f"Qiskit synthesis failed: {type(error).__name__}: {error}"],
                    {"approximation_policy": policy, "exact_equivalence_claim": False},
                )
            bound = None
            if circuit.num_qubits <= self.validation_max_qubits:
                numerical_distance = _phase_insensitive_operator_distance(circuit, compiled)
        resources.approximation_error_bound = bound
        reasons = _budget_reasons(resources, budget)
        if approximate and bound is None:
            reasons.append("approximation error is not certified by the Qiskit synthesis API")
        if bound is not None and bound > budget.max_approximation_error:
            reasons.append("certified approximation error exceeds budget")
        return SynthesisResult(
            compiled,
            resources,
            bound,
            not reasons,
            reasons,
            {
                "approximation_policy": policy,
                "approximate_synthesis": approximate,
                "exact_equivalence_claim": not approximate,
                "numerical_operator_distance_small_system_only": numerical_distance,
                "numerical_distance_is_certificate": False,
            },
        )

