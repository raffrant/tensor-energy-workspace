"""CPU-only tests for deterministic trace-guided replanning."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from time import sleep

import numpy as np
import pytest

from tensorcontract.backends.numpy import NumPyBackend
from tensorcontract.numerics import NumericalPolicy
from tensorcontract.planner import HardwareProfile
from tensorcontract.profile_guided import (
    PROFILE_GUIDED_CACHE_SCHEMA,
    PROFILE_GUIDED_REPORT_SCHEMA,
    ProfileGuidedCache,
    ProfileGuidedError,
    ProfileGuidedPolicy,
    ProfileGuidedReplanner,
    plan_signature,
)
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicPlannerOptions,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def _chain() -> tuple[SymbolicGraph, dict[str, np.ndarray], np.ndarray]:
    graph = SymbolicGraph(metadata={"workload": "profile-guided-chain"})
    for name, extent, role in (
        ("i", 100, IndexRole.FREE),
        ("a", 2, IndexRole.CONTRACTED),
        ("b", 100, IndexRole.CONTRACTED),
        ("j", 2, IndexRole.FREE),
    ):
        graph.add_index(SymbolicIndex(name, extent, role))
    metadata = {"layout": "c-contiguous"}
    graph.add_tensor(SymbolicTensor("A", ("i", "a"), (100, 2), metadata))
    graph.add_tensor(SymbolicTensor("B", ("a", "b"), (2, 100), metadata))
    graph.add_tensor(SymbolicTensor("C", ("b", "j"), (100, 2), metadata))
    graph.add_operation(
        ContractionNode("result", ("A", "B", "C"), ("i", "j"), metadata)
    )
    rng = np.random.default_rng(20)
    bindings = {
        name: np.ascontiguousarray(rng.normal(size=graph.value_shape(name)))
        for name in graph.tensors
    }
    reference = np.einsum(
        "ia,ab,bj->ij", bindings["A"], bindings["B"], bindings["C"]
    )
    return graph, bindings, reference


def _options() -> SymbolicPlannerOptions:
    return SymbolicPlannerOptions(
        strategy="input-order",
        precision_bytes=8,
        device_profile=HardwareProfile(
            name="synthetic-profile",
            bandwidth_bytes_s=1e6,
            peak_flops_s=1e6,
            kernel_launch_overhead_s=1e-6,
        ),
        numerical_policy=NumericalPolicy(
            storage_dtype="float64",
            accumulation_dtype="float64",
            maximum_relative_error=1e-12,
            deterministic=True,
        ),
    )


def _policy(**overrides: object) -> ProfileGuidedPolicy:
    values: dict[str, object] = {
        "warmup": 0,
        "repeats": 3,
        "minimum_expected_relative_improvement": 0.05,
        "minimum_measured_relative_improvement": 0.0,
        "memory_budget_bytes": 100_000,
    }
    values.update(overrides)
    return ProfileGuidedPolicy(**values)  # type: ignore[arg-type]


def test_trace_evidence_replans_and_persists_reason(tmp_path: Path) -> None:
    graph, bindings, reference = _chain()
    cache_path = tmp_path / "profile-guided-cache.json"
    cache = ProfileGuidedCache(cache_path)
    controller = ProfileGuidedReplanner(
        NumPyBackend(), options=_options(), policy=_policy(), cache=cache
    )

    result = controller.run(graph, bindings, reference=reference)

    assert result.replanning_attempted
    assert result.selected_strategy == "greedy"
    assert result.candidate is not None
    assert result.expected_improvement_source.startswith("device-profile")
    assert result.expected_relative_improvement is not None
    assert result.expected_relative_improvement > 0.9
    assert result.measured_relative_improvement is not None
    assert result.measured_relative_improvement > 0.0
    assert "both plans passed identical constraints" in result.reason
    assert result.initial.trace.validation is not None
    assert result.initial.trace.validation.passed
    assert result.candidate.trace.validation is not None
    assert result.candidate.trace.validation.passed
    assert result.selected_plan.cost.peak_memory_bytes <= 100_000
    assert result.selected_measurement is result.candidate
    assert np.allclose(result.value, reference)
    assert result.bottleneck.classification == "largest_prediction_error"
    assert result.bottleneck.predicted_seconds is not None
    assert cache.observation_count == 2

    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["schema_name"] == PROFILE_GUIDED_CACHE_SCHEMA
    assert ProfileGuidedCache(cache_path).observation_count == 2
    report = json.loads(result.to_json())
    assert report["schema_name"] == PROFILE_GUIDED_REPORT_SCHEMA
    assert report["reason"] == result.reason
    assert report["initial"]["trace"]["validation"]["passed"]

    repeated = ProfileGuidedReplanner(
        NumPyBackend(),
        options=_options(),
        policy=_policy(repeats=1),
        cache=ProfileGuidedCache(cache_path),
    ).run(graph, bindings, reference=reference)
    assert repeated.replanning_attempted
    assert repeated.expected_improvement_source == "validated candidate cache"


def test_no_runtime_evidence_means_no_speculative_replanning() -> None:
    graph, bindings, reference = _chain()
    options = replace(_options(), device_profile=None, strategy="greedy")

    result = ProfileGuidedReplanner(
        NumPyBackend(), options=options, policy=_policy(repeats=1)
    ).run(graph, bindings, reference=reference)

    assert not result.replanning_attempted
    assert result.selected_strategy == "greedy"
    assert result.candidate is None
    assert result.expected_relative_improvement is None
    assert "no cached or device-profile runtime evidence" in result.reason
    assert result.bottleneck.classification == "dominant_measured_bottleneck"


class _GreedyPenaltyBackend(NumPyBackend):
    name = "numpy-greedy-penalty"

    def _contraction(self, graph, operation, values):  # type: ignore[no-untyped-def]
        if graph.metadata.get("planned_strategy") == "greedy":
            sleep(0.002)
        return super()._contraction(graph, operation, values)


def test_measured_regression_keeps_the_original_plan() -> None:
    graph, bindings, reference = _chain()
    initial = plan_symbolic_contractions(graph, _options())

    result = ProfileGuidedReplanner(
        _GreedyPenaltyBackend(),
        options=_options(),
        policy=_policy(repeats=2, minimum_measured_relative_improvement=0.01),
    ).run(graph, bindings, reference=reference)

    assert result.replanning_attempted
    assert result.candidate is not None
    assert result.selected_strategy == "input-order"
    assert result.selected_measurement is result.initial
    assert plan_signature(result.selected_plan) == plan_signature(initial)
    assert result.measured_relative_improvement is not None
    assert result.measured_relative_improvement < 0.01
    assert "kept 'input-order'" in result.reason


class _InvalidGreedyBackend(NumPyBackend):
    name = "numpy-invalid-greedy"

    def execute(self, graph, bindings, output=None, *, trace=None):  # type: ignore[no-untyped-def]
        value = super().execute(graph, bindings, output, trace=trace)
        if graph.metadata.get("planned_strategy") == "greedy":
            return value + 1.0
        return value


def test_invalid_candidate_is_rejected_and_initial_plan_is_kept() -> None:
    graph, bindings, reference = _chain()
    result = ProfileGuidedReplanner(
        _InvalidGreedyBackend(),
        options=_options(),
        policy=_policy(repeats=1),
    ).run(graph, bindings, reference=reference)

    assert result.replanning_attempted
    assert result.candidate is None
    assert result.selected_strategy == "input-order"
    assert "failed execution or common validation" in result.reason
    assert "failed the common numerical validation" in result.reason


def test_memory_budget_is_applied_before_measurement() -> None:
    graph, bindings, reference = _chain()
    controller = ProfileGuidedReplanner(
        NumPyBackend(),
        options=_options(),
        policy=_policy(memory_budget_bytes=1_000, repeats=1),
    )

    with pytest.raises(ProfileGuidedError, match="exceeds budget 1000 bytes"):
        controller.run(graph, bindings, reference=reference)
