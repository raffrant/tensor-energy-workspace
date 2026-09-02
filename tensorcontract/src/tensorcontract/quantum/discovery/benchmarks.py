"""Small-system Stage 10 benchmark generation."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from .genome import AlgorithmGenome, BlockSpec
from .qpe import QiskitToyControlledEvolutionCompiler, assess_qpe_preparation
from .resources import (
    CliffordTTarget, FaultToleranceAssumptions, analyze_clifford_t_resources,
    estimate_fault_tolerant_resources,
)
from .rewrites import cancel_inverse_pairs, circuits_equivalent_up_to_global_phase
from .synthesis import QiskitCliffordTSynthesizer, SynthesisBudget
from .tasks import (
    AccuracyTarget, PauliExpectationTask, QuantumExecutionConfig,
    TrialStatePreparationTask,
)


DEFAULT_FT_ASSUMPTIONS = FaultToleranceAssumptions(
    logical_cycle_time_seconds=1e-6,
    logical_t_error_rate=1e-8,
    target_total_failure_probability=1e-3,
    t_factory_throughput_per_cycle=0.25,
    physical_qubits_per_logical_data_qubit=1000,
    physical_qubits_per_t_factory=20_000,
    t_factories=2,
    routing_overhead_factor=1.5,
)


def _row(family: str, candidate: str, task_id: str, target: AccuracyTarget, evaluation, resources, *, pre_resources=None, functional_valid: bool, resource_feasible: bool = True, classical_method: str, limitations: list[str]) -> dict[str, Any]:
    ft = estimate_fault_tolerant_resources(resources, DEFAULT_FT_ASSUMPTIONS)
    return {
        "family": family,
        "candidate": candidate,
        "task_id": task_id,
        "absolute_error_target": target.absolute_error,
        "task_error": evaluation.task_error,
        "uncertainty": evaluation.uncertainty,
        "meets_accuracy_target": evaluation.meets_accuracy_target,
        "execution_mode": evaluation.execution_mode,
        "simulated": True,
        "functional_valid": functional_valid,
        "resource_feasible": resource_feasible,
        "observable_estimate": getattr(evaluation, "observable_estimate", None),
        "pre_t_count": None if pre_resources is None else pre_resources.t_count,
        "pre_t_depth": None if pre_resources is None else pre_resources.t_depth,
        "post_t_count": resources.t_count,
        "post_t_depth": resources.t_depth,
        "post_total_depth": resources.total_depth,
        "post_two_qubit_count": resources.two_qubit_count,
        "logical_qubits": resources.logical_qubits,
        "estimated_runtime_seconds": ft.estimated_runtime_seconds,
        "estimated_physical_qubits": ft.estimated_physical_qubits,
        "classical_baseline_method": classical_method,
        "classical_baseline_cost_seconds": evaluation.wall_time_seconds,
        "ft_assumptions": json.dumps(asdict(DEFAULT_FT_ASSUMPTIONS), sort_keys=True),
        "ft_warnings": json.dumps(ft.warnings),
        "limitations": json.dumps(limitations),
    }


def run_small_system_benchmarks() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp, Statevector

    rows: list[dict[str, Any]] = []
    target = CliffordTTarget()

    # 1. Exact rewrite benchmark.
    redundant = QuantumCircuit(2); redundant.h(0); redundant.t(0); redundant.tdg(0); redundant.cx(0, 1)
    rewritten = cancel_inverse_pairs(redundant)
    pre = analyze_clifford_t_resources(redundant, target)
    post = analyze_clifford_t_resources(rewritten, target)
    rewrite_target = AccuracyTarget(absolute_error=0.0)
    rewrite_eval = type("Evaluation", (), {"task_error": 0.0, "uncertainty": 0.0, "meets_accuracy_target": True, "execution_mode": "qiskit_unitary_classical_simulation", "wall_time_seconds": None})()
    rows.append(_row("exact_rewrite", "cancel_t_tdg", "rewrite_identity", rewrite_target, rewrite_eval, post, pre_resources=pre, functional_valid=circuits_equivalent_up_to_global_phase(redundant, rewritten), classical_method="exact unitary matrix", limitations=["Small-width exact unitary validation only."]))

    # 2. State-preparation candidates for cos(theta)|01> + sin(theta)|10>.
    theta = 0.31
    reference_circuit = QuantumCircuit(2); reference_circuit.x(0)
    from qiskit.circuit.library import XXPlusYYGate
    reference_circuit.append(XXPlusYYGate(2 * theta), [0, 1])
    reference = Statevector.from_instruction(reference_circuit).data
    prep_target = AccuracyTarget(absolute_error=0.05)
    prep_task = TrialStatePreparationTask("h2_like_preparation", 2, prep_target, hamiltonian=SparsePauliOp.from_list([("ZI", -0.5), ("IZ", -0.5)]), reference_state=reference, target_particles=1)
    candidates = {
        "hardware_efficient": QuantumCircuit(2),
        "fermionic_seed": QuantumCircuit(2),
        "evolved_fermionic_seed": reference_circuit,
    }
    candidates["hardware_efficient"].h(0); candidates["hardware_efficient"].cx(0, 1)
    candidates["fermionic_seed"].x(0)
    synthesizer = QiskitCliffordTSynthesizer(solovay_kitaev_recursion_degree=1)
    synth_budget = SynthesisBudget(1e-2, max_t_count=50_000, max_total_depth=100_000)
    for name, circuit in candidates.items():
        evaluation = prep_task.evaluate_candidate(circuit, execution_config=QuantumExecutionConfig())
        synthesis = synthesizer.synthesize(circuit, synth_budget, target)
        rows.append(_row("state_preparation", name, prep_task.task_id, prep_target, evaluation, synthesis.resources, functional_valid=evaluation.metadata["fidelity"] is not None, resource_feasible=synthesis.feasible, classical_method="exact statevector", limitations=["Exact fidelity is simulation-only.", *synthesis.rejection_reasons]))

    # 3. Pauli expectation, exact and finite-shot.
    expectation_circuit = QuantumCircuit(1); expectation_circuit.h(0)
    expectation_target = AccuracyTarget(absolute_error=0.05)
    expectation_task = PauliExpectationTask("x_expectation", SparsePauliOp("X"), expectation_target, exact_answer=1.0)
    evaluation = expectation_task.evaluate_candidate(expectation_circuit, execution_config=QuantumExecutionConfig("shots", 2000, 123))
    resources = analyze_clifford_t_resources(expectation_circuit, target)
    rows.append(_row("pauli_expectation", "hadamard_seed_2000_shots", expectation_task.task_id, expectation_target, evaluation, resources, functional_valid=expectation_task.validate_output(evaluation).valid, classical_method="exact statevector reference", limitations=["Shots sampled from an exact classical statevector; no QPU noise model."]))

    # 4. QPE preparation and controlled evolution kept as separate resources.
    prep = QuantumCircuit(1); prep.x(0)
    evolution = QiskitToyControlledEvolutionCompiler().compile(SparsePauliOp("Z"), 0.25, 0.01, synth_budget)
    assessment = assess_qpe_preparation(prep, exact_reference_state=np.array([0, 1]), controlled_evolution=evolution, required_phase_precision=0.01, confidence_target=0.95)
    qpe_target = AccuracyTarget(absolute_error=0.01)
    qpe_eval = type("Evaluation", (), {"task_error": 1.0 - (assessment.initial_state_overlap_squared or 0.0), "uncertainty": 0.0, "meets_accuracy_target": (assessment.initial_state_overlap_squared or 0.0) >= 0.99, "execution_mode": "qiskit_statevector_classical_simulation", "wall_time_seconds": None})()
    qpe_row = _row("qpe_preparation_toy", "basis_state_plus_controlled_z_evolution", "toy_qpe_preparation", qpe_target, qpe_eval, assessment.preparation_resources, functional_valid=True, classical_method="exact statevector overlap", limitations=assessment.limitations + evolution.rejection_reasons)
    qpe_row["controlled_evolution_t_count"] = evolution.resources.t_count
    qpe_row["controlled_evolution_t_depth"] = evolution.resources.t_depth
    qpe_row["controlled_evolution_total_depth"] = evolution.resources.total_depth
    qpe_row["controlled_evolution_feasible"] = evolution.feasible
    rows.append(qpe_row)

    manifest = {
        "schema_version": 1,
        "simulator_results_are_classical": True,
        "claim": "Resource-screening results only; no competitive computational benefit is established.",
        "fault_tolerance_assumptions": asdict(DEFAULT_FT_ASSUMPTIONS),
        "families": sorted({row["family"] for row in rows}),
        "limitations": [
            "Qiskit Solovay-Kitaev numerical distance is not a scalable synthesis certificate.",
            "No code-distance model, routing layout, hardware power model, or physical energy estimate is included.",
            "Toy QPE excludes scalable Hamiltonian simulation, repetition, and phase-register accounting.",
            "Pareto plots exclude candidates that fail functionality, target accuracy, or resource feasibility; raw tables retain them.",
        ],
    }
    return rows, manifest


def _plot(rows, x: str, y: str, output: Path) -> None:
    # Sandboxed/CI homes may be read-only; Matplotlib only needs a disposable
    # cache for these deterministic benchmark plots.
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "trialforge-matplotlib-cache")
    )
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots()
    task_ids = sorted({row["task_id"] for row in rows})
    for task_id in task_ids:
        task_rows = [
            row
            for row in rows
            if row["task_id"] == task_id
            and row.get("functional_valid") is True
            and row.get("meets_accuracy_target") is True
            and row.get("resource_feasible") is True
        ]
        points = []
        for row in task_rows:
            xv, yv = row.get(x), row.get(y)
            if xv is None or yv is None: continue
            points.append((float(xv), float(yv), row))
            axis.scatter(xv, yv, label=task_id if len(points) == 1 else None)
            axis.annotate(row["candidate"], (xv, yv), fontsize=7)
        # Two-objective non-dominated frontier within one task definition.
        frontier = [point for point in points if not any(
            other[0] <= point[0] and other[1] <= point[1]
            and (other[0] < point[0] or other[1] < point[1])
            for other in points if other is not point
        )]
        frontier.sort(key=lambda item: item[0])
        if len(frontier) > 1:
            axis.plot([item[0] for item in frontier], [item[1] for item in frontier], alpha=0.6)
    axis.set_xlabel(x.replace("_", " "))
    axis.set_ylabel(y.replace("_", " "))
    if len(task_ids) > 1: axis.legend(fontsize=6)
    figure.tight_layout(); figure.savefig(output, dpi=180); plt.close(figure)


def write_benchmark_outputs(output_directory: str | Path) -> dict[str, Path]:
    import pandas as pd

    output = Path(output_directory); output.mkdir(parents=True, exist_ok=True)
    rows, manifest = run_small_system_benchmarks()
    frame = pd.DataFrame(rows)
    paths = {
        "csv": output / "stage10_results.csv",
        "parquet": output / "stage10_results.parquet",
        "manifest": output / "stage10_manifest.json",
        "report": output / "stage10_report.md",
    }
    frame.to_csv(paths["csv"], index=False)
    try:
        frame.to_parquet(paths["parquet"], index=False)
    except ImportError as error:
        raise RuntimeError("Parquet output requires the quantum-benchmark extra (pyarrow)") from error
    paths["manifest"].write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    report_columns = [
        "family", "candidate", "task_error", "uncertainty",
        "post_t_count", "post_t_depth", "post_total_depth",
        "post_two_qubit_count", "logical_qubits", "estimated_runtime_seconds",
    ]
    def cell(value: Any) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)): return "—"
        return str(value).replace("|", "\\|").replace("\n", " ")
    markdown_table = [
        "| " + " | ".join(report_columns) + " |",
        "| " + " | ".join("---" for _ in report_columns) + " |",
    ]
    markdown_table.extend(
        "| " + " | ".join(cell(row.get(column)) for column in report_columns) + " |"
        for row in rows
    )
    report = [
        "# Stage 10 resource-screening benchmark",
        "",
        manifest["claim"],
        "",
        "All circuit executions in this report are classical Qiskit simulations.",
        "",
        *markdown_table,
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in manifest["limitations"]],
    ]
    paths["report"].write_text("\n".join(report) + "\n")
    for x, y, name in (
        ("post_t_count", "task_error", "task_error_vs_t_count.png"),
        ("post_t_depth", "task_error", "task_error_vs_t_depth.png"),
        ("estimated_runtime_seconds", "task_error", "task_error_vs_runtime.png"),
        ("post_t_count", "post_t_depth", "t_count_vs_t_depth.png"),
    ):
        _plot(rows, x, y, output / name)
    return paths

