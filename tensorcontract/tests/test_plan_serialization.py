"""Stable plan persistence, comparison, and explainability tests."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from tensorcontract.symbolics import (
    CompiledPlanArtifact,
    ContractionNode,
    IndexRole,
    PLAN_SCHEMA_NAME,
    PLAN_SCHEMA_VERSION,
    PlanSerializationError,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicPlannerOptions,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def _matrix_chain() -> SymbolicGraph:
    graph = SymbolicGraph(metadata={"name": "small-chain", "seed": 7})
    for name, dimension, role in (
        ("i", 2, IndexRole.FREE),
        ("a", 3, IndexRole.CONTRACTED),
        ("b", 4, IndexRole.CONTRACTED),
        ("j", 5, IndexRole.FREE),
    ):
        graph.add_index(SymbolicIndex(name, dimension, role))
    graph.add_tensor(SymbolicTensor("A", ("i", "a"), (2, 3)))
    graph.add_tensor(SymbolicTensor("B", ("a", "b"), (3, 4)))
    graph.add_tensor(SymbolicTensor("C", ("b", "j"), (4, 5)))
    graph.add_operation(ContractionNode("result", ("A", "B", "C"), ("i", "j")))
    return graph


def _artifact(*, backend: str = "numpy") -> CompiledPlanArtifact:
    plan = plan_symbolic_contractions(
        _matrix_chain(),
        SymbolicPlannerOptions(precision_bytes=4, max_intermediate_elements=10),
    )
    return CompiledPlanArtifact.from_plan(
        plan,
        selected_backend=backend,
        backend_selection_reason="NumPy is the configured correctness backend",
        layouts={"A": "c-contiguous", "B": "c-contiguous", "C": "c-contiguous"},
        dtype_policy={
            "policy": "fixed-width",
            "precision_bytes": 4,
            "dtype": "float32",
        },
        memory_budget_bytes=256,
        numerical_tolerance=1e-6,
        device_metadata={"device": "cpu", "model": "test fixture"},
        software_metadata={"python": "test", "tensorcontract": "test"},
    )


def test_plan_json_round_trip_preserves_hash_and_execution_plan(tmp_path: Path) -> None:
    artifact = _artifact()
    payload = artifact.to_json()
    encoded = json.loads(payload)

    assert encoded["schema_name"] == PLAN_SCHEMA_NAME
    assert encoded["schema_version"] == PLAN_SCHEMA_VERSION
    assert encoded["input_network_metadata"] == {"name": "small-chain", "seed": 7}
    assert encoded["contraction_order"] == ["__plan_result_0", "result"]
    assert encoded["slicing_decisions"] == []
    assert encoded["layouts"]["A"] == "c-contiguous"
    assert encoded["dtype_precision_policy"]["dtype"] == "float32"
    assert encoded["selected_backend"] == "numpy"
    assert encoded["memory_budget_bytes"] == 256
    assert encoded["numerical_tolerance"] == pytest.approx(1e-6)
    assert encoded["value_provenance"]["measured"] == []

    restored = CompiledPlanArtifact.from_json(payload)
    restored.plan.validate()
    assert restored.stable_hash == artifact.stable_hash
    assert restored.to_json() == payload
    assert artifact.compare(restored).equivalent

    output = artifact.write_json(tmp_path / "compiled-plan.json")
    loaded = CompiledPlanArtifact.read_json(output)
    assert loaded.stable_hash == artifact.stable_hash


def test_stable_hash_detects_content_tampering() -> None:
    encoded = _artifact().to_dict()
    encoded["selected_backend"] = "torch"

    with pytest.raises(PlanSerializationError, match="hash does not match"):
        CompiledPlanArtifact.from_dict(encoded)


def test_plan_comparison_reports_relevant_decision_changes() -> None:
    original = _artifact()
    changed = replace(original, selected_backend="torch")

    comparison = original.compare(changed)
    assert not comparison.same_hash
    assert comparison.same_contraction_order
    assert not comparison.same_backend
    assert comparison.same_precision_policy
    assert comparison.same_estimated_costs
    assert comparison.differences == ("selected backend differs",)

    metadata_changed = replace(
        original, software_metadata={"python": "different", "tensorcontract": "test"}
    )
    metadata_comparison = original.compare(metadata_changed)
    assert not metadata_comparison.equivalent
    assert metadata_comparison.differences == ("other serialized metadata differs",)


def test_explanation_answers_selection_cost_memory_slicing_and_provenance() -> None:
    report = _artifact().explain()

    assert "Contraction order: selected because deterministic greedy pair selection" in report
    assert "Dominant estimated cost: result by FLOPs (40)" in report
    assert "Dominant estimated memory: __plan_result_0 (184 bytes)" in report
    assert "current planner performed no slicing under the 256-byte memory budget" in report
    assert "Backend: numpy; NumPy is the configured correctness backend" in report
    assert "analytical estimates" in report
    assert "contains no measured values" in report
    assert "ExecutionTrace" in report


def test_unstable_metadata_is_rejected_instead_of_using_repr() -> None:
    plan = plan_symbolic_contractions(_matrix_chain())
    plan.graph.metadata["unstable"] = object()
    artifact = CompiledPlanArtifact.from_plan(plan)

    with pytest.raises(PlanSerializationError, match="unsupported value type object"):
        artifact.to_json()
