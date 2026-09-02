"""Fault-tolerant algorithm discovery and Clifford+T resource screening."""

from .tasks import (
    AccuracyTarget, ClassicalBaselineResult, PauliExpectationTask,
    QuantumExecutionConfig, QuantumTask, TaskEvaluation,
    TrialStatePreparationTask, ValidationResult,
)
from .resources import (
    CliffordTResources, CliffordTTarget, FaultToleranceAssumptions,
    FaultTolerantEstimate, analyze_clifford_t_resources, circuit_hash,
    estimate_fault_tolerant_resources,
)
from .synthesis import (
    CliffordTSynthesizer, QiskitCliffordTSynthesizer, SynthesisBudget,
    SynthesisResult,
)
from .genome import (
    AlgorithmGenome, BlockSpec, CircuitBlock, CliffordBlock, EntanglingBlock,
    ExcitationBlock, FermionicGivensBlock, MeasurementAndFeedForwardBlock,
    QPEPreparationBlock, add_block, modify_entangling_topology, mutate_genome,
    perturb_continuous_parameters, remove_block, replace_block,
)
from .rewrites import (
    EXACT_REWRITE_LIBRARY, RewriteRule, apply_rewrite, cancel_inverse_pairs,
    circuits_equivalent_up_to_global_phase, commute_disjoint_gates,
    fuse_compatible_single_qubit_blocks, introduce_ancilla,
    remove_idle_ancillas, validate_rewrite,
)
from .fitness import AlgorithmFitness, FitnessCandidate, pareto_front, scheduler_score
from .qpe import (
    ControlledEvolutionCompiler, QiskitToyControlledEvolutionCompiler,
    QPEPreparationAssessment, assess_qpe_preparation,
)
from .tensor_initializer import DominantDeterminantInitializer, TensorCircuitInitializer
from .benchmarks import DEFAULT_FT_ASSUMPTIONS, run_small_system_benchmarks, write_benchmark_outputs
from .search import (
    AlgorithmDiscoveryEngine, AlgorithmDiscoveryResult, DiscoveryConfig,
    DiscoveryRecord,
)

__all__ = [name for name in globals() if not name.startswith("_")]
