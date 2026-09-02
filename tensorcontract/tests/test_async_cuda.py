"""CPU-safe tests for asynchronous schedule planning and CUDA fallback."""

from __future__ import annotations

import numpy as np
import pytest

from tensorcontract.async_cuda import (
    AsyncCUDAOptions,
    AsyncCUDAScheduler,
    AsyncCUDASchedulingError,
    build_async_schedule,
)
from tensorcontract.backends import ExecutionTrace, NumPyBackend
from tensorcontract.execution_dag import (
    execute_execution_dag,
    lower_plan_to_execution_dag,
)
from tensorcontract.symbolics import (
    ContractionNode,
    ElementwiseKind,
    ElementwiseNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    TransposeNode,
    plan_symbolic_contractions,
)


def _independent_branch_plan(size: int = 4):
    graph = SymbolicGraph(metadata={"parallel_branches": 2})
    for name, role in (
        ("i", IndexRole.FREE),
        ("k", IndexRole.CONTRACTED),
        ("l", IndexRole.CONTRACTED),
        ("j", IndexRole.FREE),
    ):
        graph.add_index(SymbolicIndex(name, size, role))
    graph.add_tensor(SymbolicTensor("A", ("i", "k"), (size, size)))
    graph.add_tensor(SymbolicTensor("B", ("k", "j"), (size, size)))
    graph.add_tensor(SymbolicTensor("C", ("i", "l"), (size, size)))
    graph.add_tensor(SymbolicTensor("D", ("l", "j"), (size, size)))
    graph.add_operation(ContractionNode("left", ("A", "B"), ("i", "j")))
    graph.add_operation(ContractionNode("right", ("C", "D"), ("i", "j")))
    graph.add_operation(
        TransposeNode("left_t", "left", ("j", "i"), {"materialize": True})
    )
    graph.add_operation(
        TransposeNode("right_t", "right", ("j", "i"), {"materialize": True})
    )
    graph.add_operation(
        ElementwiseNode(
            "result",
            ("left_t", "right_t"),
            ("j", "i"),
            ElementwiseKind.ADD,
        )
    )
    return plan_symbolic_contractions(graph)


def _numpy_bindings(size: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20260819)
    return {
        name: rng.normal(size=(size, size))
        for name in ("A", "B", "C", "D")
    }


def test_static_schedule_assigns_independent_branches_to_explicit_streams() -> None:
    dag = lower_plan_to_execution_dag(_independent_branch_plan())
    schedule = build_async_schedule(dag, compute_streams=2, use_copy_stream=True)
    entries = {entry.node_id: entry for entry in schedule.entries}

    assert schedule.has_exploitable_parallelism
    assert ("contraction:left", "contraction:right") in (
        schedule.independent_operation_pairs
    )
    assert entries["contraction:left"].stream_kind == "compute"
    assert entries["contraction:right"].stream_kind == "compute"
    assert entries["contraction:left"].stream_index == 0
    assert entries["contraction:right"].stream_index == 1
    assert entries["copy:left_t"].stream_kind == "copy"
    assert entries["copy:right_t"].stream_kind == "copy"
    assert "copy:left_t" in entries["elementwise:result"].dependencies
    assert "copy:right_t" in entries["elementwise:result"].dependencies


def test_cpu_bindings_fall_back_to_correct_single_stream_execution() -> None:
    dag = lower_plan_to_execution_dag(_independent_branch_plan())
    bindings = _numpy_bindings()
    backend = NumPyBackend()
    expected = execute_execution_dag(dag, backend, bindings).output()

    execution = AsyncCUDAScheduler().execute(
        dag, bindings, fallback_backend=backend
    )

    np.testing.assert_array_equal(execution.result.output(), expected)
    assert execution.execution_mode == "single-stream-fallback"
    assert execution.fallback_reason is not None
    assert execution.compute_stream_count == 0
    assert execution.copy_stream_count == 0
    assert execution.trace.metadata["requested_execution_mode"] == "cuda-async"
    assert execution.trace.metadata["fallback_reason"] == execution.fallback_reason
    assert ExecutionTrace.from_json(execution.trace.to_json()) == execution.trace


def test_fallback_can_be_disabled_explicitly() -> None:
    dag = lower_plan_to_execution_dag(_independent_branch_plan())
    scheduler = AsyncCUDAScheduler(AsyncCUDAOptions(allow_fallback=False))
    with pytest.raises(AsyncCUDASchedulingError, match="execution unavailable"):
        scheduler.execute(dag, _numpy_bindings())


def test_stream_count_validation() -> None:
    with pytest.raises(ValueError, match="compute_streams"):
        AsyncCUDAOptions(compute_streams=0)
    with pytest.raises(ValueError, match="compute_streams"):
        build_async_schedule(
            lower_plan_to_execution_dag(_independent_branch_plan()),
            compute_streams=0,
        )


def test_cuda_path_matches_single_stream_and_traces_waits_when_available() -> None:
    torch = pytest.importorskip("torch", reason="PyTorch is optional")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from tensorcontract.backends.torch import TorchBackend

    size = 16
    dag = lower_plan_to_execution_dag(_independent_branch_plan(size))
    generator = torch.Generator(device="cuda").manual_seed(20260819)
    bindings = {
        name: torch.randn(
            (size, size), device="cuda", dtype=torch.float32, generator=generator
        )
        for name in ("A", "B", "C", "D")
    }
    expected = execute_execution_dag(
        dag, TorchBackend(device="cuda"), bindings
    ).output()
    torch.cuda.synchronize()

    execution = AsyncCUDAScheduler().execute(dag, bindings)

    torch.testing.assert_close(execution.result.output(), expected)
    assert execution.execution_mode == "cuda-async"
    assert execution.fallback_reason is None
    waits = [
        event for event in execution.trace.events
        if event.kind == "synchronization"
        and event.metadata.get("reason")
        == "preserve DAG dependency across CUDA streams"
    ]
    assert waits
    assert execution.trace.events[-1].name == "cuda-final-completion"
    assert execution.trace.metadata["stream_priority_is_hint"] is True
