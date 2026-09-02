"""Tests for execution-DAG lowering, lifetimes, persistence, and execution."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from tensorcontract.backends import NumPyBackend
from tensorcontract.execution_dag import (
    EXECUTION_DAG_SCHEMA,
    ExecutionDAG,
    ExecutionDAGError,
    ExecutionDAGNode,
    ExecutionIndex,
    ExecutionOperationKind,
    execute_execution_dag,
    lower_plan_to_execution_dag,
)
from tensorcontract.symbolics import (
    ContractionNode,
    ElementwiseKind,
    ElementwiseNode,
    IndexRole,
    ReductionNode,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    TransposeNode,
    plan_symbolic_contractions,
)
from tensorcontract.symbolics.plan_serialization import CompiledPlanArtifact


def _plan():
    graph = SymbolicGraph(metadata={"test": "execution-dag"})
    graph.add_index(SymbolicIndex("i", 2, IndexRole.FREE))
    graph.add_index(SymbolicIndex("k", 3, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("j", 2, IndexRole.FREE))
    graph.add_tensor(SymbolicTensor("A", ("i", "k"), (2, 3)))
    graph.add_tensor(SymbolicTensor("B", ("k", "j"), (3, 2)))
    graph.add_tensor(SymbolicTensor("bias", ("i", "j"), (2, 2)))
    graph.add_operation(ContractionNode("contract", ("A", "B"), ("i", "j")))
    graph.add_operation(
        ElementwiseNode(
            "shifted",
            ("contract", "bias"),
            ("i", "j"),
            ElementwiseKind.ADD,
        )
    )
    graph.add_operation(
        TransposeNode("transposed", "shifted", ("j", "i"), {"materialize": True})
    )
    graph.add_operation(ReductionNode("result", "transposed", ("i",), ("j",)))
    return plan_symbolic_contractions(graph)


def _bindings() -> dict[str, np.ndarray]:
    return {
        "A": np.arange(6.0).reshape(2, 3),
        "B": np.arange(6.0).reshape(3, 2),
        "bias": np.ones((2, 2)),
    }


def test_compiled_plan_lowers_to_all_required_operation_kinds() -> None:
    artifact = CompiledPlanArtifact.from_plan(
        _plan(), selected_backend="numpy", backend_selection_reason="test"
    )
    dag = lower_plan_to_execution_dag(artifact)
    kinds = {node.kind for node in dag.nodes}

    assert {
        ExecutionOperationKind.ALLOCATE,
        ExecutionOperationKind.CONTRACTION,
        ExecutionOperationKind.TRANSPOSE,
        ExecutionOperationKind.COPY,
        ExecutionOperationKind.REDUCTION,
        ExecutionOperationKind.FREE,
    } <= kinds
    assert ExecutionOperationKind.ELEMENTWISE in kinds
    assert dag.output_names == ("result",)
    assert dag.metadata["single_stream"] is True
    assert "copy:transposed" in dag.report()


def test_single_stream_dag_matches_existing_backend_result() -> None:
    plan = _plan()
    backend = NumPyBackend()
    bindings = _bindings()
    expected = backend.execute(plan.graph, bindings, "result")

    result = execute_execution_dag(
        lower_plan_to_execution_dag(plan), backend, bindings
    )

    np.testing.assert_array_equal(result.output(), expected)
    assert result.scheduled_node_ids.index("reduction:result") < (
        result.scheduled_node_ids.index("free:transposed")
    )
    assert result.peak_live_values > 0


def test_json_round_trip_is_stable_and_inspectable(tmp_path) -> None:
    dag = lower_plan_to_execution_dag(_plan())
    restored = ExecutionDAG.from_json(dag.to_json())

    assert restored == dag
    assert restored.to_json() == dag.to_json()
    payload = json.loads(dag.to_json())
    assert payload["schema_name"] == EXECUTION_DAG_SCHEMA
    assert payload["nodes"][0]["kind"] == "allocate"
    output = dag.write_json(tmp_path / "execution-dag.json")
    assert ExecutionDAG.read_json(output) == dag


def test_dependency_order_and_buffer_lifetimes_are_explicit() -> None:
    dag = lower_plan_to_execution_dag(_plan())
    schedule = dag.schedule()
    positions = {node.node_id: position for position, node in enumerate(schedule)}
    for node in schedule:
        assert all(positions[dependency] < positions[node.node_id] for dependency in node.dependencies)

    assert positions["contraction:contract"] < positions["elementwise:shifted"]
    assert positions["elementwise:shifted"] < positions["transpose:transposed"]
    assert positions["transpose:transposed"] < positions["copy:transposed"]
    assert positions["copy:transposed"] < positions["reduction:result"]
    assert positions["contraction:contract"] < positions["free:A"]
    assert positions["elementwise:shifted"] < positions["free:contract"]
    assert positions["copy:transposed"] < positions["free:__dag_transpose_view_transposed"]
    assert positions["reduction:result"] < positions["free:transposed"]


def test_branch_join_depends_on_both_producers() -> None:
    graph = SymbolicGraph()
    for name in ("i", "a", "j", "b"):
        graph.add_index(SymbolicIndex(name, 2, IndexRole.CONTRACTED))
    graph.add_tensor(SymbolicTensor("A", ("i", "a"), (2, 2)))
    graph.add_tensor(SymbolicTensor("B", ("a", "j"), (2, 2)))
    graph.add_tensor(SymbolicTensor("C", ("i", "b"), (2, 2)))
    graph.add_tensor(SymbolicTensor("D", ("b", "j"), (2, 2)))
    graph.add_operation(ContractionNode("left", ("A", "B"), ("i", "j")))
    graph.add_operation(ContractionNode("right", ("C", "D"), ("i", "j")))
    graph.add_operation(ContractionNode("result", ("left", "right"), ()))
    dag = lower_plan_to_execution_dag(plan_symbolic_contractions(graph))
    join = next(node for node in dag.nodes if node.node_id == "contraction:result")

    assert "contraction:left" in join.dependencies
    assert "contraction:right" in join.dependencies


def test_use_after_free_and_missing_producer_edge_are_rejected() -> None:
    nodes = (
        ExecutionDAGNode(
            "allocate:x",
            ExecutionOperationKind.ALLOCATE,
            outputs=("x",),
            attributes={"external_binding": True},
        ),
        ExecutionDAGNode(
            "free:x",
            ExecutionOperationKind.FREE,
            dependencies=("allocate:x",),
            inputs=("x",),
        ),
        ExecutionDAGNode(
            "allocate:y",
            ExecutionOperationKind.ALLOCATE,
            dependencies=("free:x",),
            outputs=("y",),
        ),
        ExecutionDAGNode(
            "copy:y",
            ExecutionOperationKind.COPY,
            dependencies=("allocate:y", "free:x"),
            inputs=("x",),
            outputs=("y",),
        ),
    )
    invalid = ExecutionDAG(
        (ExecutionIndex("i", 1, IndexRole.FREE),),
        nodes,
        ("y",),
    )
    with pytest.raises(ExecutionDAGError, match="reads freed value"):
        invalid.validate()

    valid = lower_plan_to_execution_dag(_plan())
    contraction = next(
        node for node in valid.nodes if node.node_id == "contraction:contract"
    )
    broken = replace(
        contraction,
        dependencies=tuple(
            dependency for dependency in contraction.dependencies
            if dependency != "allocate:A"
        ),
    )
    output_allocation = next(
        node for node in valid.nodes if node.node_id == "allocate:contract"
    )
    broken_allocation = replace(
        output_allocation,
        dependencies=tuple(
            dependency for dependency in output_allocation.dependencies
            if dependency != "allocate:A"
        ),
    )
    malformed = replace(
        valid,
        nodes=tuple(
            broken if node is contraction else (
                broken_allocation if node is output_allocation else node
            )
            for node in valid.nodes
        ),
    )
    with pytest.raises(ExecutionDAGError, match="lacks a dependency edge"):
        malformed.validate()
