"""Deterministic constrained search over typed algorithm genomes."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Sequence

from .fitness import AlgorithmFitness, FitnessCandidate, pareto_front, scheduler_score
from .genome import AlgorithmGenome, BlockSpec, mutate_genome
from .resources import CliffordTTarget, FaultToleranceAssumptions, estimate_fault_tolerant_resources
from .synthesis import QiskitCliffordTSynthesizer, SynthesisBudget, SynthesisResult
from .tasks import QuantumExecutionConfig, QuantumTask, TaskEvaluation, ValidationResult


@dataclass(frozen=True)
class DiscoveryConfig:
    generations: int = 5
    population_size: int = 8
    seed: int = 12345

    def __post_init__(self) -> None:
        if self.generations < 1 or self.population_size < 1:
            raise ValueError("discovery generations and population size must be positive")


@dataclass
class DiscoveryRecord:
    generation: int
    genome: AlgorithmGenome
    evaluation: TaskEvaluation
    validation: ValidationResult
    synthesis: SynthesisResult
    fitness: AlgorithmFitness


@dataclass
class AlgorithmDiscoveryResult:
    task_id: str
    records: list[DiscoveryRecord]
    pareto_candidate_ids: list[str]
    classical_baseline: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def manifest(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "pareto_candidate_ids": self.pareto_candidate_ids,
            "candidate_count": len(self.records),
            "simulator_results_are_classical": True,
            "claim": "Candidate-algorithm resource screening only; no competitive advantage conclusion.",
            "metadata": self.metadata,
            "objective_vectors": {
                record.genome.genome_hash: record.fitness.objective_vector()
                for record in self.records
            },
        }


class AlgorithmDiscoveryEngine:
    """Constrained evolutionary scheduler preserving complete objective data."""

    def __init__(self, task: QuantumTask, synthesis_budget: SynthesisBudget, *, target: CliffordTTarget = CliffordTTarget(), config: DiscoveryConfig = DiscoveryConfig(), fault_tolerance_assumptions: FaultToleranceAssumptions | None = None):
        self.task = task
        self.synthesis_budget = synthesis_budget
        self.target = target
        self.config = config
        self.ft_assumptions = fault_tolerance_assumptions
        self.synthesizer = QiskitCliffordTSynthesizer(solovay_kitaev_recursion_degree=1)

    def _accuracy_target_id(self) -> str:
        target = getattr(self.task, "accuracy_target", None)
        payload = repr(target).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    def _evaluate(self, genome: AlgorithmGenome, generation: int, execution_config: QuantumExecutionConfig) -> DiscoveryRecord:
        circuit = genome.build()
        evaluation = self.task.evaluate_candidate(circuit, execution_config=execution_config)
        validation = self.task.validate_output(evaluation)
        synthesis = self.synthesizer.synthesize(circuit, self.synthesis_budget, self.target)
        rejection_reasons = list(validation.reasons) + list(synthesis.rejection_reasons)
        runtime = None
        physical_qubits = None
        if self.ft_assumptions is not None:
            estimate = estimate_fault_tolerant_resources(synthesis.resources, self.ft_assumptions)
            runtime = estimate.estimated_runtime_seconds
            physical_qubits = estimate.estimated_physical_qubits
        fitness = AlgorithmFitness(
            evaluation.task_error,
            evaluation.uncertainty,
            evaluation.meets_accuracy_target if validation.valid else False,
            synthesis.resources.t_count,
            synthesis.resources.t_depth,
            synthesis.resources.two_qubit_count,
            synthesis.resources.total_depth,
            synthesis.resources.total_qubits,
            runtime,
            physical_qubits,
            None,
            {"functional_validation": float(validation.valid), "resource_feasibility": float(synthesis.feasible)},
            rejection_reasons,
        )
        return DiscoveryRecord(generation, genome, evaluation, validation, synthesis, fitness)

    def discover(self, initial_genomes: Sequence[AlgorithmGenome], *, execution_config: QuantumExecutionConfig = QuantumExecutionConfig(), mutation_pool: Sequence[BlockSpec] = ()) -> AlgorithmDiscoveryResult:
        if not initial_genomes:
            raise ValueError("discovery requires at least one initial genome")
        population = list(initial_genomes[: self.config.population_size])
        records: list[DiscoveryRecord] = []
        seen: set[str] = set()
        for generation in range(self.config.generations):
            generation_records = []
            for genome in population:
                if genome.genome_hash in seen: continue
                seen.add(genome.genome_hash)
                record = self._evaluate(genome, generation, execution_config)
                records.append(record); generation_records.append(record)
            if generation + 1 == self.config.generations: break
            ranked = sorted(generation_records or records, key=lambda record: (scheduler_score(record.fitness), record.genome.genome_hash))
            parents = ranked[: max(1, min(len(ranked), self.config.population_size // 2 or 1))]
            population = [record.genome for record in parents]
            mutation_index = 0
            while len(population) < self.config.population_size:
                parent = parents[mutation_index % len(parents)].genome
                seed = self.config.seed + generation * self.config.population_size + mutation_index
                population.append(mutate_genome(parent, seed=seed, replacement_pool=mutation_pool))
                mutation_index += 1
        candidates = [
            FitnessCandidate(record.genome.genome_hash, self.task.task_id, self._accuracy_target_id(), record.fitness)
            for record in records
        ]
        frontier = pareto_front(candidates)
        return AlgorithmDiscoveryResult(
            self.task.task_id,
            records,
            [candidate.candidate_id for candidate in frontier],
            self.task.evaluate_classical_baseline(),
            {
                "seed": self.config.seed,
                "generations": self.config.generations,
                "population_size": self.config.population_size,
                "same_task_and_accuracy_target_enforced": True,
                "scalar_score_use": "scheduler only",
            },
        )

