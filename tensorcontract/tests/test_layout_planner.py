"""Tests for the narrow joint contraction-order and layout planner."""

from __future__ import annotations

import pytest

from tensorcontract.layout import (
    LayoutKind,
    LayoutPlannerOptions,
    LayoutPlanningError,
    LayoutRequirement,
    TensorLayout,
    backend_layout_capabilities,
    plan_batched_matrix_chain_layouts,
)
from tensorcontract.planner import HardwareProfile
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
)


def _chain() -> tuple[SymbolicGraph, dict[str, int]]:
    dimensions = {"b": 2, "i": 8, "k": 2, "j": 8, "l": 2}
    graph = SymbolicGraph()
    for name, dimension in dimensions.items():
        role = IndexRole.BATCH if name == "b" else (
            IndexRole.CONTRACTED if name in ("k", "j") else IndexRole.FREE
        )
        graph.add_index(SymbolicIndex(name, dimension, role))
    graph.add_tensor(SymbolicTensor("A", ("b", "i", "k"), (2, 8, 2)))
    graph.add_tensor(SymbolicTensor("B", ("b", "k", "j"), (2, 2, 8)))
    graph.add_tensor(SymbolicTensor("C", ("b", "j", "l"), (2, 8, 2)))
    graph.add_operation(ContractionNode("result", ("A", "B", "C"), ("b", "i", "l")))
    return graph, dimensions


def _layouts(graph: SymbolicGraph, dimensions: dict[str, int]) -> dict[str, TensorLayout]:
    return {
        name: TensorLayout.contiguous(graph.value_indices(name), dimensions)
        for name in graph.tensors
    }


def test_layout_representation_distinguishes_order_kind_and_strides() -> None:
    contiguous = TensorLayout.contiguous(("b", "i", "k"), {"b": 2, "i": 3, "k": 4})
    strided = TensorLayout(LayoutKind.STRIDED, ("b", "k", "i"), (2, 4, 3), (12, 1, 4))

    assert contiguous.kind is LayoutKind.CONTIGUOUS
    assert contiguous.strides == (12, 4, 1)
    assert strided.kind is LayoutKind.STRIDED
    assert strided.index_order == ("b", "k", "i")
    assert strided.strides != contiguous.strides


def test_joint_search_selects_lower_flop_order_and_fused_output() -> None:
    graph, dimensions = _chain()
    report = plan_batched_matrix_chain_layouts(
        graph,
        "result",
        input_layouts=_layouts(graph, dimensions),
        required_output_layout=LayoutRequirement(
            LayoutKind.CONTIGUOUS, ("b", "l", "i")
        ),
        backend="numpy",
    )

    assert report.selected.candidate_id == (
        "right-first/preserve-intermediate/fuse-output-permutation"
    )
    assert report.selected.estimated_flops == 128
    assert report.selected.estimated_layout_transformation_bytes == 0
    baseline = next(
        candidate for candidate in report.candidates
        if candidate.candidate_id == "right-first/preserve-intermediate/materialize-output"
    )
    assert baseline.estimated_layout_transformation_bytes == 256
    assert report.selected.estimated_total_data_movement_bytes == (
        baseline.estimated_total_data_movement_bytes - 256
    )
    assert "All byte and runtime values are estimates" in report.selection_reason


def test_every_requested_layout_action_is_compared_when_supported() -> None:
    graph, dimensions = _chain()
    report = plan_batched_matrix_chain_layouts(
        graph,
        "result",
        input_layouts=_layouts(graph, dimensions),
        required_output_layout=LayoutRequirement(
            LayoutKind.CONTIGUOUS, ("b", "l", "i")
        ),
    )
    actions = {
        decision.action
        for candidate in report.candidates
        for decision in candidate.decisions
    }
    assert {
        "materialize-intermediate-transpose",
        "change-next-access-order",
        "preserve-intermediate",
        "materialize-output",
        "fuse-output-permutation",
    } <= actions
    access_candidate = next(
        candidate for candidate in report.candidates
        if "change-next-access-order" in candidate.candidate_id
    )
    assert access_candidate.contains_uncalibrated_strided_access
    assert access_candidate.decisions[0].output_layout.kind is LayoutKind.STRIDED
    assert "strided-access runtime is uncalibrated" in access_candidate.explain()


def test_backend_without_fusion_materializes_required_output() -> None:
    graph, dimensions = _chain()
    report = plan_batched_matrix_chain_layouts(
        graph,
        "result",
        input_layouts=_layouts(graph, dimensions),
        required_output_layout=LayoutRequirement(
            LayoutKind.CONTIGUOUS, ("b", "l", "i")
        ),
        backend="triton",
    )

    assert report.selected.decisions[-1].action == "materialize-output"
    assert report.selected.estimated_layout_transformation_bytes == 256
    assert not any(
        decision.fused
        for candidate in report.candidates
        for decision in candidate.decisions
    )
    assert not any(
        "change-next-access-order" in candidate.candidate_id
        for candidate in report.candidates
    )


def test_hardware_model_combines_compute_and_layout_costs() -> None:
    graph, dimensions = _chain()
    hardware = HardwareProfile(
        name="toy",
        peak_flops_s=100.0,
        bandwidth_bytes_s=200.0,
        layout_bandwidth_bytes_s=50.0,
        kernel_launch_overhead_s=0.1,
    )
    report = plan_batched_matrix_chain_layouts(
        graph,
        "result",
        input_layouts=_layouts(graph, dimensions),
        required_output_layout=LayoutRequirement(
            LayoutKind.CONTIGUOUS, ("b", "l", "i")
        ),
        options=LayoutPlannerOptions(precision_bytes=4, hardware=hardware),
    )

    assert report.selected.estimated_runtime_seconds is not None
    materialized = next(
        candidate for candidate in report.candidates
        if candidate.candidate_id == "right-first/preserve-intermediate/materialize-output"
    )
    assert materialized.estimated_runtime_seconds > report.selected.estimated_runtime_seconds
    assert "modeled runtime" in report.selection_reason


def test_invalid_requirement_and_backend_layout_are_rejected() -> None:
    graph, dimensions = _chain()
    layouts = _layouts(graph, dimensions)
    with pytest.raises(LayoutPlanningError, match="must permute"):
        plan_batched_matrix_chain_layouts(
            graph,
            "result",
            input_layouts=layouts,
            required_output_layout=LayoutRequirement(
                LayoutKind.CONTIGUOUS, ("b", "l", "missing")
            ),
        )

    layouts["A"] = TensorLayout(
        LayoutKind.STRIDED,
        ("b", "i", "k"),
        (2, 8, 2),
        (16, 1, 8),
    )
    with pytest.raises(LayoutPlanningError, match="does not support strided"):
        plan_batched_matrix_chain_layouts(
            graph,
            "result",
            input_layouts=layouts,
            required_output_layout=LayoutRequirement(
                LayoutKind.CONTIGUOUS, ("b", "i", "l")
            ),
            backend="triton",
        )


def test_capabilities_are_explicit_for_existing_backends() -> None:
    assert backend_layout_capabilities("numpy").supports_fused_output_permutation
    assert backend_layout_capabilities("torch").supports_strided_contractions
    assert not backend_layout_capabilities("triton").supports_fused_output_permutation
    with pytest.raises(LayoutPlanningError, match="unknown backend"):
        backend_layout_capabilities("imaginary")
