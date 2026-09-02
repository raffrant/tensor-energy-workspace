"""Stage 18 scientific numerical-policy tests."""

from __future__ import annotations

import numpy as np
import pytest

from tensorcontract import NumericalPolicy, assess_numerical_output
from tensorcontract.autotune import (
    AutotuneCache,
    BatchedMatmulAutotuner,
    CANONICAL_BATCHED_MATMUL_EQUATION,
    CandidateRunner,
    DeviceFingerprint,
)
from tensorcontract.backends import ExecutionTrace
from tensorcontract.kernels import KernelCandidate, KernelCandidateRegistry, KernelRequest
from tensorcontract.symbolics import (
    CompiledPlanArtifact,
    ContractionNode,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicPlannerOptions,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def test_default_policy_does_not_enable_fp16_or_tf32() -> None:
    policy = NumericalPolicy()

    assert policy.storage_dtype == "complex64"
    assert policy.accumulation_dtype == "complex128"
    assert not policy.allow_tf32
    assert policy.deterministic


def test_workload_relevant_metrics_are_measured_and_enforced() -> None:
    reference = np.asarray([1.0, 0.0], dtype=np.complex128)
    actual = np.asarray([np.sqrt(1.0 - 1e-4), 1e-2], dtype=np.complex128)
    policy = NumericalPolicy(
        storage_dtype="complex128",
        accumulation_dtype="complex128",
        maximum_relative_error=2e-2,
        maximum_absolute_error=2e-2,
        maximum_norm_drift=1e-12,
        maximum_observable_error=1e-3,
        maximum_fidelity_error=2e-4,
        deterministic=True,
    )
    assessment = assess_numerical_output(
        actual,
        reference,
        policy,
        observable_actual=0.5005,
        observable_reference=0.5,
        alternate_outputs=(actual.copy(),),
    )

    assert assessment.passed
    assert assessment.relative_tensor_error is not None
    assert assessment.norm_drift == pytest.approx(0.0, abs=1e-14)
    assert assessment.observable_error == pytest.approx(5e-4)
    assert assessment.fidelity_error == pytest.approx(1e-4)
    assert assessment.reproducibility_error == 0.0

    changed_order = actual.copy()
    changed_order[1] += 1e-8
    rejected = assess_numerical_output(
        actual,
        reference,
        policy,
        observable_actual=0.5005,
        observable_reference=0.5,
        alternate_outputs=(changed_order,),
    )
    assert not rejected.passed
    assert any("deterministic policy" in reason for reason in rejected.rejection_reasons)


def test_registry_rejects_accumulation_mismatch_and_uncontrolled_tf32() -> None:
    registry = KernelCandidateRegistry()
    registry.register(KernelCandidate(
        "unsafe-fast", "contraction", "mock", "float32",
        deterministic=True, device_types=("cuda",),
        metadata={"accumulation_dtype": "float32", "may_use_tf32": True},
    ))
    request = KernelRequest(
        operation="contraction",
        dtype="float32",
        input_shapes=((2, 2), (2, 2)),
        output_shape=(2, 2),
        layouts=("contiguous", "contiguous"),
        device_type="cuda",
        numerical_policy=NumericalPolicy(
            storage_dtype="float32",
            accumulation_dtype="float64",
            deterministic=True,
        ),
        available_backends=("mock",),
    )

    evaluation = registry.evaluate(request)[0]
    assert not evaluation.compatible
    assert any("accumulation dtype" in reason for reason in evaluation.rejection_reasons)
    assert any("TF32 is forbidden" in reason for reason in evaluation.rejection_reasons)


def _small_plan(policy: NumericalPolicy | None = None):
    graph = SymbolicGraph()
    for name, size in (("b", 2), ("i", 2), ("k", 3), ("j", 4)):
        graph.add_index(SymbolicIndex(name, size))
    graph.add_tensor(SymbolicTensor("A", ("b", "i", "k"), (2, 2, 3)))
    graph.add_tensor(SymbolicTensor("B", ("b", "k", "j"), (2, 3, 4)))
    graph.add_operation(ContractionNode("result", ("A", "B"), ("b", "i", "j")))
    return plan_symbolic_contractions(
        graph,
        SymbolicPlannerOptions(precision_bytes=4, numerical_policy=policy),
    )


def test_faster_inaccurate_candidate_is_rejected_and_explained(tmp_path, monkeypatch) -> None:
    policy = NumericalPolicy(
        storage_dtype="float32",
        accumulation_dtype="float64",
        maximum_relative_error=1e-6,
        maximum_absolute_error=1e-6,
        deterministic=True,
    )
    registry = KernelCandidateRegistry()
    for candidate_id in ("slow-accurate", "fast-inaccurate"):
        registry.register(KernelCandidate(
            candidate_id, "contraction", "mock", "float32",
            deterministic=True, device_types=("cuda",),
            metadata={"accumulation_dtype": "float64", "may_use_tf32": False},
        ))
    request = KernelRequest(
        operation="contraction",
        dtype="float32",
        input_shapes=((2, 2, 3), (2, 3, 4)),
        output_shape=(2, 2, 4),
        layouts=("contiguous", "contiguous"),
        device_type="cuda",
        numerical_policy=policy,
        available_backends=("mock",),
    )
    reference = np.ones((2, 2, 4), dtype=np.float64)
    tuner = BatchedMatmulAutotuner(
        registry, AutotuneCache(tmp_path / "numerical-cache.json"), warmup=0, repeats=1
    )
    measured: list[str] = []

    def measure(runner: CandidateRunner):
        measured.append(runner.candidate_id)
        return (2.0, (2.0,)) if runner.candidate_id == "slow-accurate" else (0.1, (0.1,))

    monkeypatch.setattr(tuner.harness, "measure", measure)
    report = tuner.tune(
        request,
        device=DeviceFingerprint("Synthetic", "9.0", "12.1", {"mock": "1"}),
        equation=CANONICAL_BATCHED_MATMUL_EQUATION,
        strides=((6, 3, 1), (12, 4, 1)),
        runners={
            "slow-accurate": CandidateRunner("slow-accurate", lambda: reference.copy()),
            "fast-inaccurate": CandidateRunner(
                "fast-inaccurate", lambda: reference + 1e-3
            ),
        },
        reference=reference,
    )

    assert report.selected_candidate.candidate_id == "slow-accurate"
    assert measured == ["slow-accurate"]
    rejected = next(
        item for item in report.measurements if item.candidate_id == "fast-inaccurate"
    )
    assert rejected.rejection_reason is not None
    assert "relative tensor error" in rejected.rejection_reason

    artifact = CompiledPlanArtifact.from_plan(
        _small_plan(policy),
        selected_backend="mock",
        backend_selection_reason=report.reason,
        numerical_decisions=(
            f"fast-inaccurate rejected: {rejected.rejection_reason}",
            "slow-accurate selected after numerical validation",
        ),
    )
    explanation = artifact.explain()
    assert "storage=float32" in explanation
    assert "accumulation=float64" in explanation
    assert "fast-inaccurate rejected" in explanation
    assert CompiledPlanArtifact.from_json(artifact.to_json()).stable_hash == artifact.stable_hash
    trace = ExecutionTrace.start("mock", plan=artifact.plan)
    assert trace.metadata["plan_numerical_policy"]["accumulation_dtype"] == "float64"


def test_planner_rejects_storage_width_mismatch() -> None:
    with pytest.raises(ValueError, match="storage requires 8 bytes"):
        SymbolicPlannerOptions(
            precision_bytes=4,
            numerical_policy=NumericalPolicy(
                storage_dtype="complex64",
                accumulation_dtype="complex128",
            ),
        )
