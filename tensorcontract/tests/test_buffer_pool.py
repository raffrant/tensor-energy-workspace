"""Reusable buffer compatibility, lifecycle, and NumPy integration tests."""

from __future__ import annotations

import numpy as np
import pytest

from tensorcontract.buffers import BufferPoolError, BufferSpec, ReusableBufferPool
from tensorcontract.backends.numpy import NumPyBackend
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def _spec(
    *,
    shape: tuple[int, ...] = (2, 2),
    dtype: str = "<f8",
    device: str = "cpu",
    layout: str = "c-contiguous",
    itemsize: int = 8,
) -> BufferSpec:
    return BufferSpec(shape, dtype, device, layout, itemsize)


def test_non_overlapping_exact_specs_reuse_the_same_buffer() -> None:
    pool = ReusableBufferPool()
    allocated: list[object] = []

    def allocate(_: BufferSpec) -> object:
        value = object()
        allocated.append(value)
        return value

    first = pool.acquire("first", _spec(), allocate)
    pool.release("first")
    second = pool.acquire("second", _spec(), allocate)

    assert second is first
    assert len(allocated) == 1
    statistics = pool.statistics()
    assert statistics.acquisitions == 2
    assert statistics.allocations == 1
    assert statistics.reuses == 1
    assert statistics.allocations_avoided == 1
    assert statistics.releases == 1
    assert statistics.reused_bytes == 32


def test_overlapping_lifetimes_cannot_reuse_an_active_buffer() -> None:
    pool = ReusableBufferPool()
    allocate = lambda _: object()

    first = pool.acquire("first", _spec(), allocate)
    second = pool.acquire("second", _spec(), allocate)

    assert second is not first
    statistics = pool.statistics()
    assert statistics.allocations == 2
    assert statistics.reuses == 0
    assert statistics.peak_live_buffers == 2
    assert statistics.peak_live_bytes == 64


@pytest.mark.parametrize(
    "incompatible",
    [
        _spec(dtype="<f4", itemsize=4),
        _spec(device="cuda:0"),
        _spec(layout="f-contiguous"),
        _spec(shape=(4, 1)),
    ],
    ids=("dtype", "device", "layout", "shape"),
)
def test_incompatible_requirements_allocate_instead_of_reusing(
    incompatible: BufferSpec,
) -> None:
    pool = ReusableBufferPool()
    allocated: list[object] = []

    def allocate(_: BufferSpec) -> object:
        value = object()
        allocated.append(value)
        return value

    pool.acquire("first", _spec(), allocate)
    pool.release("first")
    pool.acquire("second", incompatible, allocate)

    assert len(allocated) == 2
    assert pool.statistics().reuses == 0


def test_failed_allocation_does_not_publish_an_active_buffer() -> None:
    pool = ReusableBufferPool()

    def fail(_: BufferSpec) -> object:
        raise MemoryError("synthetic allocation failure")

    with pytest.raises(MemoryError, match="synthetic allocation failure"):
        pool.acquire("failed", _spec(), fail)

    statistics = pool.statistics()
    assert statistics.acquisitions == 1
    assert statistics.allocation_failures == 1
    assert statistics.allocations == 0
    assert statistics.live_buffers == 0
    with pytest.raises(BufferPoolError, match="not active"):
        pool.release("failed")


def _linear_plan_and_bindings():
    graph = SymbolicGraph(metadata={"workload": "four-matrix-chain"})
    for name, role in (
        ("i", IndexRole.FREE),
        ("a", IndexRole.CONTRACTED),
        ("b", IndexRole.CONTRACTED),
        ("c", IndexRole.CONTRACTED),
        ("j", IndexRole.FREE),
    ):
        graph.add_index(SymbolicIndex(name, 2, role))
    for name, indices in (
        ("A", ("i", "a")),
        ("B", ("a", "b")),
        ("C", ("b", "c")),
        ("D", ("c", "j")),
    ):
        graph.add_tensor(SymbolicTensor(name, indices, (2, 2)))
    graph.add_operation(ContractionNode("ab", ("A", "B"), ("i", "b")))
    graph.add_operation(ContractionNode("abc", ("ab", "C"), ("i", "c")))
    graph.add_operation(ContractionNode("result", ("abc", "D"), ("i", "j")))
    bindings = {
        name: np.arange(offset, offset + 4, dtype=np.float64).reshape(2, 2)
        for name, offset in zip(("A", "B", "C", "D"), (1, 5, 9, 13))
    }
    return plan_symbolic_contractions(graph), bindings


def test_numpy_runtime_reduces_intermediate_allocations_using_liveness() -> None:
    plan, bindings = _linear_plan_and_bindings()
    backend = NumPyBackend()
    expected = backend.execute(plan.graph, bindings)

    execution = backend.execute_plan_with_pool(plan, bindings)

    assert np.array_equal(execution.value, expected)
    assert np.array_equal(
        execution.value,
        bindings["A"] @ bindings["B"] @ bindings["C"] @ bindings["D"],
    )
    statistics = execution.statistics
    assert statistics.acquisitions == 3
    assert statistics.allocations == 2
    assert statistics.reuses == 1
    assert statistics.allocations_avoided == 1
    assert statistics.releases == 2
    assert statistics.live_buffers == 1
    assert statistics.free_buffers == 1
    assert statistics.allocated_bytes == 64
    assert statistics.reused_bytes == 32
