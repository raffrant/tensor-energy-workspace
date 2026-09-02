"""Toy QPE-compatible preparation and controlled-evolution interfaces."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
import warnings

import numpy as np

from .resources import CliffordTResources, CliffordTTarget, analyze_clifford_t_resources
from .synthesis import QiskitCliffordTSynthesizer, SynthesisBudget, SynthesisResult


@runtime_checkable
class ControlledEvolutionCompiler(Protocol):
    def compile(self, hamiltonian: Any, evolution_time: float, precision_target: float, budget: SynthesisBudget) -> SynthesisResult: ...


@dataclass
class QPEPreparationAssessment:
    initial_state_overlap_squared: float | None
    preparation_resources: CliffordTResources
    controlled_evolution_resources: CliffordTResources | None
    required_phase_precision: float | None
    confidence_target: float | None
    limitations: list[str]


class QiskitToyControlledEvolutionCompiler:
    """Small Pauli-evolution path, not scalable chemistry QPE compilation."""
    def __init__(self, *, target: CliffordTTarget = CliffordTTarget(), synthesizer=None):
        self.target = target
        self.synthesizer = synthesizer or QiskitCliffordTSynthesizer(solovay_kitaev_recursion_degree=1)

    def compile(self, hamiltonian: Any, evolution_time: float, precision_target: float, budget: SynthesisBudget) -> SynthesisResult:
        if evolution_time <= 0 or precision_target <= 0:
            raise ValueError("evolution time and precision target must be positive")
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import PauliEvolutionGate
        if hamiltonian.num_qubits > 3:
            raise ValueError("toy controlled evolution is limited to three system qubits")
        circuit = QuantumCircuit(hamiltonian.num_qubits + 1)
        from scipy.sparse import SparseEfficiencyWarning
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
            gate = PauliEvolutionGate(hamiltonian, time=evolution_time).control(1)
        circuit.append(gate, range(hamiltonian.num_qubits + 1))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
            result = self.synthesizer.synthesize(circuit, budget, self.target)
        result.metadata.update({
            "method": "Qiskit PauliEvolutionGate control",
            "precision_target": precision_target,
            "full_qpe": False,
            "limitations": "No phase register, repetition count, scalable Hamiltonian simulation, or error-correction accounting.",
        })
        return result


def assess_qpe_preparation(preparation_circuit, *, exact_reference_state=None, controlled_evolution: SynthesisResult | None = None, required_phase_precision: float | None = None, confidence_target: float | None = None, target: CliffordTTarget = CliffordTTarget()) -> QPEPreparationAssessment:
    overlap = None
    if exact_reference_state is not None:
        from qiskit.quantum_info import Statevector
        reference = np.asarray(exact_reference_state, dtype=complex).reshape(-1)
        reference /= np.linalg.norm(reference)
        prepared = Statevector.from_instruction(preparation_circuit).data
        overlap = float(abs(np.vdot(reference, prepared)) ** 2)
    limitations = [
        "Exact-reference overlap is a classical small-system simulation metric.",
        "Assessment excludes phase-register, repetition, Hamiltonian-simulation scaling, and full error-correction overhead.",
        "This is not a scalable QPE resource estimate.",
    ]
    return QPEPreparationAssessment(
        overlap,
        analyze_clifford_t_resources(preparation_circuit, target),
        None if controlled_evolution is None else controlled_evolution.resources,
        required_phase_precision,
        confidence_target,
        limitations,
    )

