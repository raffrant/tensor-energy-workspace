"""Constrained multi-objective fitness and Pareto selection."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class AlgorithmFitness:
    task_error: float | None
    uncertainty: float | None
    meets_accuracy_target: bool | None
    t_count: int | None
    t_depth: int | None
    two_qubit_count: int | None
    total_depth: int | None
    total_qubits: int | None
    estimated_logical_runtime: float | None
    estimated_physical_qubits: int | None
    estimated_energy_joules: float | None
    score_components: dict[str, float] = field(default_factory=dict)
    rejection_reasons: list[str] = field(default_factory=list)

    @property
    def feasible(self) -> bool:
        return self.meets_accuracy_target is True and not self.rejection_reasons

    def objective_vector(self) -> tuple[float, ...]:
        values = (
            self.task_error, self.uncertainty, self.t_count, self.t_depth,
            self.two_qubit_count, self.total_depth, self.total_qubits,
            self.estimated_physical_qubits, self.estimated_logical_runtime,
        )
        return tuple(float("inf") if value is None else float(value) for value in values)


@dataclass(frozen=True)
class FitnessCandidate:
    candidate_id: str
    task_id: str
    accuracy_target_id: str
    fitness: AlgorithmFitness


def _dominates(left: AlgorithmFitness, right: AlgorithmFitness) -> bool:
    a, b = left.objective_vector(), right.objective_vector()
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def pareto_front(candidates: Sequence[FitnessCandidate]) -> list[FitnessCandidate]:
    feasible = [candidate for candidate in candidates if candidate.fitness.feasible]
    definitions = {(candidate.task_id, candidate.accuracy_target_id) for candidate in feasible}
    if len(definitions) > 1:
        raise ValueError("Pareto comparison requires the same task definition and accuracy target")
    return [
        candidate for candidate in feasible
        if not any(_dominates(other.fitness, candidate.fitness) for other in feasible if other is not candidate)
    ]


def scheduler_score(fitness: AlgorithmFitness) -> float:
    """Scalar scheduling heuristic; never a replacement for the objective vector."""
    if not fitness.feasible: return float("inf")
    vector = fitness.objective_vector()
    weights = (10.0, 5.0, 1.0, 2.0, 0.5, 0.25, 1.0, 1e-6, 1.0)
    return sum(weight * value for weight, value in zip(weights, vector))

