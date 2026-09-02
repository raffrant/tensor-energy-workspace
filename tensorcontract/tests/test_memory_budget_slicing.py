"""Memory-budget validation and exact closed-index slicing tests."""

from __future__ import annotations

import numpy as np
import pytest

from tensorcontract.backend import execute_numpy
from tensorcontract.ir import Index, TensorNetwork, TensorNode
from tensorcontract.liveness import analyze_plan_liveness
from tensorcontract.planner import (
    MemoryBudgetError,
    PlanConstraints,
    plan_contraction,
)


def _matrix_network() -> TensorNetwork:
    network = TensorNetwork(open_indices=("i", "j"), metadata={"case": "2x4-by-4x2"})
    network.add_index(Index("i", 2))
    network.add_index(Index("k", 4))
    network.add_index(Index("j", 2))
    network.add_node(
        TensorNode("left", ("i", "k"), data=np.arange(8.0).reshape(2, 4))
    )
    network.add_node(
        TensorNode("right", ("k", "j"), data=np.arange(8.0).reshape(4, 2))
    )
    return network


def test_over_budget_plan_is_sliced_and_remains_numerically_exact() -> None:
    network = _matrix_network()
    ordinary = plan_contraction(network, PlanConstraints(precision_bytes=8)).selected
    sliced_result = plan_contraction(
        network,
        PlanConstraints(precision_bytes=8, memory_budget_bytes=100),
    )
    sliced = sliced_result.selected

    assert analyze_plan_liveness(ordinary).estimated_peak_live_memory_bytes == 160
    assert sliced.memory_budget_bytes == 100
    assert sliced.estimated_peak_memory_before_slicing == 160
    assert sliced.slicing_indices == ("k",)
    assert sliced.slicing_dimensions == (("k", 4),)
    assert sliced.estimated_peak_memory_after_slicing == 96
    assert sliced.estimated_peak_memory_after_slicing <= sliced.memory_budget_bytes
    assert sliced in sliced_result.candidates
    assert "selected closed indices greedily" in sliced.slicing_reason

    expected = execute_numpy(network, ordinary)
    actual = execute_numpy(network, sliced)
    assert np.array_equal(actual, expected)
    assert np.array_equal(actual, network.nodes["left"].data @ network.nodes["right"].data)

    report = sliced.report()
    assert "peak_before_slicing=160" in report
    assert "slicing_indices=('k',)" in report
    assert "peak_after_slicing=96" in report


def test_budget_that_already_fits_does_not_slice() -> None:
    plan = plan_contraction(
        _matrix_network(),
        PlanConstraints(precision_bytes=8, memory_budget_bytes=160),
    ).selected

    assert plan.slicing_indices == ()
    assert plan.estimated_peak_memory_before_slicing == 160
    assert plan.estimated_peak_memory_after_slicing == 160
    assert plan.slicing_reason == "estimated peak already satisfies the memory budget"


def test_impossible_budget_is_rejected_with_peak_and_supported_minimum() -> None:
    with pytest.raises(MemoryBudgetError) as captured:
        plan_contraction(
            _matrix_network(),
            PlanConstraints(precision_bytes=8, memory_budget_bytes=95),
        )

    message = str(captured.value)
    assert "memory budget 95 bytes is impossible" in message
    assert "peak before slicing is 160 bytes" in message
    assert "smallest supported exact-slicing peak is 96 bytes" in message
    assert "indices ('k',)" in message


def test_memory_budget_must_be_positive() -> None:
    with pytest.raises(ValueError, match="limits must be positive"):
        PlanConstraints(memory_budget_bytes=0)
