import json

import numpy as np
import pytest

pytest.importorskip(
    "qiskit",
    reason="fault-tolerant discovery tests require the optional quantum extra",
)

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from tensorcontract.quantum.discovery import (
    AccuracyTarget, AlgorithmDiscoveryEngine, AlgorithmFitness, AlgorithmGenome,
    BlockSpec, CliffordTTarget, DiscoveryConfig,
    DominantDeterminantInitializer, FaultToleranceAssumptions,
    FitnessCandidate,
    PauliExpectationTask, QiskitCliffordTSynthesizer,
    QiskitToyControlledEvolutionCompiler,
    QuantumExecutionConfig, RewriteRule, SynthesisBudget,
    TrialStatePreparationTask, analyze_clifford_t_resources,
    apply_rewrite, cancel_inverse_pairs, circuits_equivalent_up_to_global_phase,
    assess_qpe_preparation, estimate_fault_tolerant_resources, mutate_genome,
    pareto_front, validate_rewrite,
)
from tensorcontract.quantum.discovery.benchmarks import write_benchmark_outputs


def test_exact_t_count_tdg_and_parallel_depth():
    circuit = QuantumCircuit(2)
    circuit.t(0)
    circuit.tdg(1)
    resources = analyze_clifford_t_resources(circuit)
    assert resources.t_count == 2
    assert resources.t_depth == 1


def test_t_depth_serializes_wire_dependencies():
    circuit = QuantumCircuit(2)
    circuit.t(0)
    circuit.h(0)
    circuit.tdg(0)
    circuit.t(1)
    resources = analyze_clifford_t_resources(circuit)
    assert resources.t_count == 3
    assert resources.t_depth == 2


def test_unsupported_rotation_is_rejected_by_strict_analysis():
    circuit = QuantumCircuit(1)
    circuit.ry(0.123, 0)
    with pytest.raises(ValueError, match=r"strict Clifford\+T decomposition"):
        analyze_clifford_t_resources(circuit)


def test_exact_rewrite_cancels_after_functional_validation():
    circuit = QuantumCircuit(1)
    circuit.t(0)
    circuit.tdg(0)
    before = analyze_clifford_t_resources(circuit)
    rewritten = cancel_inverse_pairs(circuit)
    after = analyze_clifford_t_resources(rewritten)
    assert circuits_equivalent_up_to_global_phase(circuit, rewritten)
    assert before.t_count == 2 and after.t_count == 0


@pytest.mark.parametrize("width", [1, 2, 3])
def test_exact_rewrite_library_validates_all_supported_small_widths(width):
    circuit = QuantumCircuit(width)
    for qubit in range(width):
        circuit.h(qubit); circuit.h(qubit); circuit.t(qubit); circuit.tdg(qubit)
    for rule in __import__("tensorcontract.quantum.discovery", fromlist=["EXACT_REWRITE_LIBRARY"]).EXACT_REWRITE_LIBRARY:
        assert validate_rewrite(rule, circuit, exact_path=True)


def test_approximate_rewrite_cannot_enter_exact_path():
    rule = RewriteRule("approx", "documented toy approximation", lambda _: True, lambda circuit: circuit, "task_approximate", 1e-3)
    with pytest.raises(ValueError, match="approximate rewrite"):
        validate_rewrite(rule, QuantumCircuit(1), exact_path=True)


def test_genome_json_hash_budget_and_deterministic_mutation():
    genome = AlgorithmGenome(
        2,
        [
            BlockSpec("qpe_preparation", {"occupied_orbitals": [0]}),
            BlockSpec("fermionic_givens", {"qubit_a": 0, "qubit_b": 1, "parameter_name": "theta"}),
        ],
        {"theta": 0.2},
        "trial_preparation",
        {"seed": 7},
    )
    restored = AlgorithmGenome.from_json(genome.to_json())
    assert restored.genome_hash == genome.genome_hash
    assert not restored.validate(connectivity={(0, 1)})
    assert mutate_genome(genome, seed=99).to_json() == mutate_genome(genome, seed=99).to_json()
    strict = SynthesisBudget(0.0, max_t_count=0)
    assert restored.validate(synthesis_budget=strict)  # parameterized Givens is uncertified/infeasible


def test_pauli_expectation_exact_and_finite_shots():
    task = PauliExpectationTask("z0", SparsePauliOp("Z"), AccuracyTarget(absolute_error=0.1), exact_answer=1.0)
    circuit = QuantumCircuit(1)
    exact = task.evaluate_candidate(circuit, execution_config=QuantumExecutionConfig())
    sampled = task.evaluate_candidate(circuit, execution_config=QuantumExecutionConfig("shots", 1000, 4))
    assert exact.observable_estimate == pytest.approx(1.0)
    assert sampled.observable_estimate == pytest.approx(1.0)
    assert exact.meets_accuracy_target and task.validate_output(exact).valid
    assert "classical_simulation" in exact.execution_mode


def test_trial_preparation_fidelity_energy_and_sector():
    reference = np.zeros(4); reference[1] = 1.0
    task = TrialStatePreparationTask(
        "one-electron", 2, AccuracyTarget(absolute_error=1e-12),
        hamiltonian=SparsePauliOp("IZ"), reference_state=reference, target_particles=1,
    )
    circuit = QuantumCircuit(2); circuit.x(0)
    result = task.evaluate_candidate(circuit, execution_config=QuantumExecutionConfig())
    assert result.metadata["fidelity"] == pytest.approx(1.0)
    assert result.metadata["particle_number_sector_weight"] == pytest.approx(1.0)
    assert result.metadata["fidelity_simulation_only"] is True
    assert result.meets_accuracy_target


def test_fault_tolerance_factory_and_depth_bottlenecks_and_warning():
    circuit = QuantumCircuit(1)
    for _ in range(10): circuit.t(0)
    resources = analyze_clifford_t_resources(circuit)
    factory = FaultToleranceAssumptions(1e-6, 1e-3, 1e-4, 0.1, 1000, 10000, 1)
    result = estimate_fault_tolerant_resources(resources, factory)
    assert result.factory_limited_cycles > result.depth_limited_cycles
    assert any("N_T" in warning for warning in result.warnings)
    assert not hasattr(result, "estimated_energy_joules")
    fast_factory = FaultToleranceAssumptions(1e-6, 1e-9, 0.01, 100.0, 1000, 10000, 1)
    depth_result = estimate_fault_tolerant_resources(resources, fast_factory)
    assert depth_result.depth_limited_cycles >= depth_result.factory_limited_cycles


def test_qiskit_approximate_synthesis_is_numerically_checked_but_uncertified():
    circuit = QuantumCircuit(1); circuit.ry(0.2, 0)
    result = QiskitCliffordTSynthesizer(solovay_kitaev_recursion_degree=1).synthesize(
        circuit, SynthesisBudget(0.1), CliffordTTarget()
    )
    assert not result.feasible
    assert result.approximation_error_bound is None
    assert result.metadata["numerical_operator_distance_small_system_only"] is not None
    assert result.metadata["numerical_distance_is_certificate"] is False


def test_tensor_initializer_uses_dominant_determinant_without_exact_mps_claim():
    state = np.zeros(4); state[1] = np.sqrt(0.9); state[2] = np.sqrt(0.1)
    genome = DominantDeterminantInitializer().initialize_from_mps(
        state, n_qubits=2, budget=SynthesisBudget(0.0, max_t_count=0)
    )
    assert genome.metadata["generic_exact_mps_compilation"] is False
    assert genome.metadata["retained_basis_weight"] == pytest.approx(0.9)
    assert Statevector.from_instruction(genome.build()).probabilities()[1] == pytest.approx(1.0)


def test_pareto_only_compares_same_task_and_accuracy_target():
    def fitness(error, t_count):
        return AlgorithmFitness(error, 0.0, True, t_count, t_count, 0, t_count, 1, None, None, None, {}, [])
    candidates = [
        FitnessCandidate("a", "task", "1e-3", fitness(0.01, 10)),
        FitnessCandidate("b", "task", "1e-3", fitness(0.02, 20)),
    ]
    assert [item.candidate_id for item in pareto_front(candidates)] == ["a"]
    incompatible = candidates + [FitnessCandidate("c", "other", "1e-3", fitness(0.0, 1))]
    with pytest.raises(ValueError, match="same task"):
        pareto_front(incompatible)


def test_toy_qpe_separates_preparation_and_controlled_evolution_resources():
    evolution = QiskitToyControlledEvolutionCompiler().compile(
        SparsePauliOp("Z"), 0.25, 0.01, SynthesisBudget(0.01)
    )
    preparation = QuantumCircuit(1); preparation.x(0)
    assessment = assess_qpe_preparation(
        preparation, exact_reference_state=np.array([0.0, 1.0]),
        controlled_evolution=evolution, required_phase_precision=0.01,
        confidence_target=0.95,
    )
    assert assessment.initial_state_overlap_squared == pytest.approx(1.0)
    assert assessment.controlled_evolution_resources is evolution.resources
    assert any("not a scalable QPE" in item for item in assessment.limitations)


def test_benchmark_artifacts_and_claims_discipline(tmp_path):
    paths = write_benchmark_outputs(tmp_path)
    assert all(path.is_file() for path in paths.values())
    assert (tmp_path / "task_error_vs_t_count.png").is_file()
    assert (tmp_path / "task_error_vs_t_depth.png").is_file()
    assert (tmp_path / "task_error_vs_runtime.png").is_file()
    assert (tmp_path / "t_count_vs_t_depth.png").is_file()
    manifest = json.loads(paths["manifest"].read_text())
    report = paths["report"].read_text().lower()
    assert manifest["simulator_results_are_classical"] is True
    assert manifest["fault_tolerance_assumptions"]
    assert "classical qiskit simulations" in report
    assert "quantum advantage achieved" not in report
    assert "demonstrates quantum advantage" not in report


def test_discovery_engine_is_deterministic_and_preserves_objectives():
    task = PauliExpectationTask(
        "discover_z", SparsePauliOp("Z"), AccuracyTarget(absolute_error=0.01),
        exact_answer=1.0,
    )
    initial = AlgorithmGenome(1, [], {}, "expectation", {"seed": 2})
    pool = [BlockSpec("clifford", {"operations": [["x", [0]]]})]
    engine = AlgorithmDiscoveryEngine(
        task, SynthesisBudget(0.0, max_t_count=0),
        config=DiscoveryConfig(generations=2, population_size=2, seed=8),
    )
    first = engine.discover([initial], mutation_pool=pool)
    second = engine.discover([initial], mutation_pool=pool)
    assert first.pareto_candidate_ids == second.pareto_candidate_ids
    assert first.manifest()["objective_vectors"] == second.manifest()["objective_vectors"]
    assert first.metadata["same_task_and_accuracy_target_enforced"] is True
    assert first.manifest()["simulator_results_are_classical"] is True
