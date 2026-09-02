"""Hand-computable checks for the analytical symbolic-plan cost model."""

from __future__ import annotations

import numpy as np
import pytest

from tensorcontract.ir import Index, TensorNetwork, TensorNode
from tensorcontract.planner import HardwareProfile, PlanConstraints, plan_contraction
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicPlannerOptions,
    SymbolicTensor,
    TransposeNode,
    plan_symbolic_contractions,
)


def _matrix_graph() -> SymbolicGraph:
    graph = SymbolicGraph(metadata={"workload": "2x3-by-3x4"})
    graph.add_index(SymbolicIndex("i", 2, IndexRole.FREE))
    graph.add_index(SymbolicIndex("k", 3, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("j", 4, IndexRole.FREE))
    graph.add_tensor(SymbolicTensor("left", ("i", "k"), (2, 3)))
    graph.add_tensor(SymbolicTensor("right", ("k", "j"), (3, 4)))
    graph.add_operation(
        ContractionNode("result", ("left", "right"), ("i", "j"))
    )
    return graph


def _matrix_chain() -> SymbolicGraph:
    graph = SymbolicGraph(metadata={"workload": "2x3-by-3x4-by-4x5"})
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


def test_matrix_chain_costs_are_hand_computable() -> None:
    plan = plan_symbolic_contractions(
        _matrix_chain(), SymbolicPlannerOptions(precision_bytes=4)
    )

    first, second = plan.steps
    assert first.dependencies == ("A", "B")
    assert first.estimated_flops == 24
    assert first.estimated_input_bytes_read == (6 + 12) * 4
    assert first.estimated_output_bytes_written == 8 * 4
    assert first.estimated_temporary_bytes == 8 * 4
    assert first.arithmetic_intensity == pytest.approx(24 / 104)
    assert first.estimated_peak_live_memory_bytes == (6 + 12 + 20 + 8) * 4
    assert first.estimated_kernel_count == 1
    assert first.estimated_host_device_transfer_bytes is None
    assert first.estimated_layout_transformation_bytes == 0
    assert first.estimated_runtime_seconds is None

    assert second.estimated_flops == 40
    assert second.estimated_input_bytes_read == (8 + 20) * 4
    assert second.estimated_output_bytes_written == 10 * 4
    assert second.estimated_temporary_bytes == 0
    assert second.estimated_peak_live_memory_bytes == (8 + 20 + 10) * 4

    assert plan.cost.total_flops == 64
    assert plan.cost.total_input_bytes_read == 184
    assert plan.cost.total_output_bytes_written == 72
    assert plan.cost.total_temporary_bytes == 32
    assert plan.cost.arithmetic_intensity == pytest.approx(64 / 256)
    assert plan.cost.peak_memory_bytes == 184
    assert plan.cost.kernel_count == 2
    assert plan.cost.total_host_device_transfer_bytes is None
    assert plan.cost.total_layout_transformation_bytes == 0
    assert plan.cost.estimated_runtime_seconds is None


def test_explicit_device_profile_estimates_transfer_and_runtime() -> None:
    profile = HardwareProfile(
        name="toy-device",
        device="cuda:0",
        peak_flops_s=100.0,
        bandwidth_bytes_s=100.0,
        host_device_bandwidth_bytes_s=50.0,
        kernel_launch_overhead_s=0.1,
    )
    plan = plan_symbolic_contractions(
        _matrix_graph(),
        SymbolicPlannerOptions(
            precision_bytes=1,
            device_profile=profile,
            input_device="cpu",
            output_device="cpu",
        ),
    )
    step = plan.steps[0]

    assert step.estimated_flops == 24
    assert step.estimated_input_bytes_read == 18
    assert step.estimated_output_bytes_written == 8
    assert step.estimated_host_device_transfer_bytes == 26
    assert step.arithmetic_intensity == pytest.approx(24 / 26)
    # max(compute=0.24, memory=0.26) + transfer=0.52 + launch=0.10
    assert step.estimated_runtime_seconds == pytest.approx(0.88)
    assert plan.cost.total_host_device_transfer_bytes == 26
    assert plan.cost.estimated_runtime_seconds == pytest.approx(0.88)


def test_transpose_reports_layout_bytes_and_cost_without_double_counting() -> None:
    graph = SymbolicGraph()
    graph.add_index(SymbolicIndex("i", 2))
    graph.add_index(SymbolicIndex("j", 3))
    graph.add_tensor(SymbolicTensor("source", ("i", "j"), (2, 3)))
    graph.add_operation(TransposeNode("result", "source", ("j", "i")))
    profile = HardwareProfile(
        name="toy-layout-device",
        device="cpu",
        peak_flops_s=1_000.0,
        bandwidth_bytes_s=100.0,
        layout_bandwidth_bytes_s=50.0,
        kernel_launch_overhead_s=0.1,
    )
    plan = plan_symbolic_contractions(
        graph,
        SymbolicPlannerOptions(precision_bytes=2, device_profile=profile),
    )
    step = plan.steps[0]

    assert step.estimated_flops == 0
    assert step.estimated_input_bytes_read == 12
    assert step.estimated_output_bytes_written == 12
    assert step.estimated_layout_transformation_bytes == 24
    assert step.estimated_layout_transformation_seconds == pytest.approx(0.48)
    assert step.arithmetic_intensity == 0.0
    # max(memory=0.24, layout=0.48) + launch=0.10
    assert step.estimated_runtime_seconds == pytest.approx(0.58)


def test_missing_transfer_bandwidth_keeps_runtime_unknown() -> None:
    profile = HardwareProfile(
        name="incomplete-device",
        device="cuda:0",
        peak_flops_s=100.0,
        bandwidth_bytes_s=100.0,
    )
    plan = plan_symbolic_contractions(
        _matrix_graph(),
        SymbolicPlannerOptions(
            precision_bytes=1,
            device_profile=profile,
            input_device="cpu",
        ),
    )
    assert plan.steps[0].estimated_host_device_transfer_bytes == 18
    assert plan.steps[0].estimated_runtime_seconds is None
    assert plan.cost.estimated_runtime_seconds is None


def test_device_profile_is_preserved_on_the_plan() -> None:
    profile = HardwareProfile(
        name="valid",
        memory_bytes=1,
        bandwidth_bytes_s=1.0,
        peak_flops_s=1.0,
    )
    plan = plan_symbolic_contractions(
        _matrix_graph(), SymbolicPlannerOptions(device_profile=profile)
    )
    assert plan.device_profile == profile
    plan.validate()


def test_invalid_device_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="compute rate must be positive"):
        HardwareProfile(name="invalid", peak_flops_s=0.0)


def test_primary_planner_exposes_the_same_hand_computable_signals() -> None:
    network = TensorNetwork(open_indices=("i", "j"))
    for name, dimension in (("i", 2), ("k", 3), ("j", 4)):
        network.add_index(Index(name, dimension))
    network.add_node(TensorNode("left", ("i", "k"), data=np.ones((2, 3))))
    network.add_node(TensorNode("right", ("k", "j"), data=np.ones((3, 4))))
    profile = HardwareProfile(
        name="toy-cpu",
        bandwidth_bytes_s=1_000.0,
        peak_flops_s=100.0,
        kernel_launch_overhead_s=0.01,
    )

    plan = plan_contraction(
        network,
        PlanConstraints(precision_bytes=8, hardware=profile),
    ).selected
    step = plan.steps[0]

    assert step.flops == 24
    assert step.estimated_input_bytes_read == 144
    assert step.estimated_output_bytes_written == 64
    assert step.estimated_temporary_bytes == 0
    assert step.arithmetic_intensity == pytest.approx(24 / 208)
    assert step.estimated_peak_live_memory_bytes == 208
    assert step.estimated_kernel_count == 1
    assert step.estimated_host_device_transfer_bytes is None
    assert step.estimated_layout_transformation_bytes == 0
    assert step.estimated_runtime_seconds == pytest.approx(0.25)

    assert plan.total_input_bytes_read == 144
    assert plan.total_output_bytes_written == 64
    assert plan.total_temporary_bytes == 0
    assert plan.arithmetic_intensity == pytest.approx(24 / 208)
    assert plan.estimated_peak_live_memory_bytes == 208
    assert plan.kernel_count == 1
    assert plan.estimated_runtime_seconds == pytest.approx(0.25)
