"""Minimal tensor-informed seeds for algorithm discovery."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from .genome import AlgorithmGenome, BlockSpec
from .synthesis import SynthesisBudget


def _mps_amplitude(cores: list[np.ndarray], bits: tuple[int, ...]) -> complex:
    """Contract a binary open-boundary MPS at one basis configuration."""
    if len(cores) != len(bits):
        raise ValueError("MPS site and bit counts differ")
    environment = np.ones(1, dtype=np.complex128)
    for site, (raw_core, bit) in enumerate(zip(cores, bits)):
        core = np.asarray(raw_core)
        if core.ndim != 3 or core.shape[1] != 2:
            raise ValueError(f"MPS core {site} must have shape (left,2,right)")
        if environment.size != core.shape[0]:
            raise ValueError(f"MPS bond mismatch before site {site}")
        environment = environment @ core[:, int(bit), :]
    if environment.size != 1:
        raise ValueError("final MPS bond dimension must be one")
    return complex(environment[0])


@runtime_checkable
class TensorCircuitInitializer(Protocol):
    def initialize_from_mps(self, mps: Any, *, n_qubits: int, budget: SynthesisBudget) -> AlgorithmGenome: ...


class DominantDeterminantInitializer:
    """Seed from the largest MPS computational-basis amplitude.

    This discards all non-reference correlation and is not generic exact
    MPS-to-circuit compilation.
    """
    def initialize_from_mps(self, mps: Any, *, n_qubits: int, budget: SynthesisBudget) -> AlgorithmGenome:
        if not 1 <= n_qubits <= 16:
            raise ValueError("minimal exhaustive MPS initializer supports 1--16 qubits")
        source = getattr(mps, "mps", mps)
        target_particles = getattr(mps, "n_particles", None)
        if hasattr(source, "to_dense"):
            source = source.to_dense()
        if isinstance(source, np.ndarray):
            vector = np.asarray(source, dtype=complex).reshape(-1)
            if vector.size != 2**n_qubits: raise ValueError("dense MPS size mismatch")
            amplitude = lambda index: vector[index]
        else:
            cores = [np.asarray(core) for core in source]
            if len(cores) != n_qubits: raise ValueError("MPS core count mismatch")
            amplitude = lambda index: _mps_amplitude(cores, tuple((index >> q) & 1 for q in range(n_qubits)))
        candidates = [index for index in range(2**n_qubits) if target_particles is None or index.bit_count() == target_particles]
        index = max(candidates, key=lambda value: abs(amplitude(value)))
        coefficient = complex(amplitude(index))
        occupied = tuple(qubit for qubit in range(n_qubits) if (index >> qubit) & 1)
        genome = AlgorithmGenome(
            n_qubits,
            [BlockSpec("qpe_preparation", {"occupied_orbitals": list(occupied)})],
            {},
            "tensor_network_informed_state_preparation",
            {
                "initializer": "dominant_determinant",
                "retained_basis_weight": abs(coefficient) ** 2,
                "approximation": "all non-dominant MPS amplitudes discarded",
                "generic_exact_mps_compilation": False,
                "particle_number_preserved": target_particles is not None,
            },
        )
        reasons = genome.validate(synthesis_budget=budget)
        if reasons: raise ValueError(f"tensor seed violates synthesis budget: {reasons}")
        return genome

