"""Intermediate lifetime and legal buffer-reuse analysis tests."""

from __future__ import annotations

import numpy as np

from tensorcontract import (
    Index,
    PlanConstraints,
    TensorNetwork,
    TensorNode,
)
from tensorcontract.liveness import analyze_plan_liveness
from tensorcontract.planner import build_ordered_plan
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicPlannerOptions,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def _linear_symbolic_plan():
    graph = SymbolicGraph(metadata={"topology": "linear"})
    for name, role in (
        ("i", IndexRole.FREE),
        ("a", IndexRole.CONTRACTED),
        ("b", IndexRole.CONTRACTED),
        ("c", IndexRole.CONTRACTED),
        ("j", IndexRole.FREE),
    ):
        graph.add_index(SymbolicIndex(name, 2, role))
    graph.add_tensor(SymbolicTensor("A", ("i", "a"), (2, 2)))
    graph.add_tensor(SymbolicTensor("B", ("a", "b"), (2, 2)))
    graph.add_tensor(SymbolicTensor("C", ("b", "c"), (2, 2)))
    graph.add_tensor(SymbolicTensor("D", ("c", "j"), (2, 2)))
    graph.add_operation(ContractionNode("ab", ("A", "B"), ("i", "b")))
    graph.add_operation(ContractionNode("abc", ("ab", "C"), ("i", "c")))
    graph.add_operation(ContractionNode("result", ("abc", "D"), ("i", "j")))
    return plan_symbolic_contractions(
        graph, SymbolicPlannerOptions(precision_bytes=8)
    )


def _branching_symbolic_plan():
    graph = SymbolicGraph(metadata={"topology": "branching"})
    for name, dimension, role in (
        ("i", 2, IndexRole.CONTRACTED),
        ("a", 2, IndexRole.CONTRACTED),
        ("j", 2, IndexRole.CONTRACTED),
        ("b", 2, IndexRole.CONTRACTED),
    ):
        graph.add_index(SymbolicIndex(name, dimension, role))
    graph.add_tensor(SymbolicTensor("A", ("i", "a"), (2, 2)))
    graph.add_tensor(SymbolicTensor("B", ("a", "j"), (2, 2)))
    graph.add_tensor(SymbolicTensor("C", ("i", "b"), (2, 2)))
    graph.add_tensor(SymbolicTensor("D", ("b", "j"), (2, 2)))
    graph.add_operation(ContractionNode("left", ("A", "B"), ("i", "j")))
    graph.add_operation(ContractionNode("right", ("C", "D"), ("i", "j")))
    graph.add_operation(ContractionNode("result", ("left", "right"), ()))
    return plan_symbolic_contractions(
        graph, SymbolicPlannerOptions(precision_bytes=8)
    )


def test_linear_plan_reports_lifetimes_peak_and_legal_reuse() -> None:
    report = analyze_plan_liveness(_linear_symbolic_plan())
    by_name = {item.name: item for item in report.lifetimes}

    assert by_name["A"].lifetime == (-1, 0)
    assert by_name["D"].lifetime == (-1, 2)
    assert by_name["ab"].lifetime == (0, 1)
    assert by_name["ab"].bytes == 32
    assert by_name["abc"].lifetime == (1, 2)
    assert by_name["result"].lifetime == (2, 3)
    assert report.estimated_peak_live_memory_bytes == 160
    assert report.peak_step == 0

    reuse_pairs = {
        (item.released_tensor, item.reusable_by)
        for item in report.reuse_opportunities
    }
    assert reuse_pairs == {("ab", "result")}
    assert report.reuse_opportunities[0].available_after_step == 1
    assert report.reuse_opportunities[0].capacity_bytes == 32
    assert "analysis only: no buffers were allocated or reused" in report.report()


def test_branching_plan_keeps_both_branches_live_until_join() -> None:
    report = analyze_plan_liveness(_branching_symbolic_plan())
    by_name = {item.name: item for item in report.intermediates}

    assert tuple(by_name) == ("left", "right", "result")
    assert by_name["left"].lifetime == (0, 2)
    assert by_name["right"].lifetime == (1, 2)
    assert by_name["result"].lifetime == (2, 3)
    assert report.estimated_peak_live_memory_bytes == 160
    assert report.peak_step == 0
    assert report.reuse_opportunities == ()


def test_primary_contraction_plan_is_supported_without_allocating_buffers() -> None:
    network = TensorNetwork(open_indices=("i", "j"))
    for name in ("i", "a", "b", "c", "j"):
        network.add_index(Index(name, 2))
    for name, indices in (
        ("A", ("i", "a")),
        ("B", ("a", "b")),
        ("C", ("b", "c")),
        ("D", ("c", "j")),
    ):
        network.add_node(TensorNode(name, indices, data=np.ones((2, 2))))
    plan = build_ordered_plan(
        network,
        (("A", "B"), ("_t0", "C"), ("_t1", "D")),
        constraints=PlanConstraints(precision_bytes=8),
    )

    report = analyze_plan_liveness(plan)
    assert report.plan_type == "ContractionPlan"
    assert tuple(item.name for item in report.intermediates) == ("_t0", "_t1", "_t2")
    assert tuple(item.lifetime for item in report.intermediates) == ((0, 1), (1, 2), (2, 3))
    assert report.estimated_peak_live_memory_bytes == plan.estimated_peak_live_memory_bytes
    assert tuple(
        (item.released_tensor, item.reusable_by)
        for item in report.reuse_opportunities
    ) == (("_t0", "_t2"),)


def test_liveness_report_table_has_deterministic_order_and_columns() -> None:
    report = analyze_plan_liveness(_linear_symbolic_plan()).report()
    assert report.splitlines()[0] == (
        "intermediate   bytes   created_at   last_use   lifetime"
    )
    assert report.index("ab") < report.index("abc") < report.index("result")
