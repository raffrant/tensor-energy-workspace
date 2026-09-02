"""Validate and benchmark the narrow Stage 12 layout decision."""

from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter_ns
from typing import Callable

import numpy as np

from tensorcontract.layout import (
    LayoutKind,
    LayoutRequirement,
    TensorLayout,
    plan_batched_matrix_chain_layouts,
)
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
)


def _measure(function: Callable[[], np.ndarray], warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        function()
    samples: list[float] = []
    for _ in range(repeats):
        started = perf_counter_ns()
        function()
        samples.append((perf_counter_ns() - started) / 1_000_000_000.0)
    return median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--contracted", type=int, default=32)
    parser.add_argument("--middle", type=int, default=64)
    parser.add_argument("--columns", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    arguments = parser.parse_args()
    if arguments.warmup < 0 or arguments.repeats < 1:
        parser.error("warmup must be nonnegative and repeats positive")

    dimensions = {
        "b": arguments.batch,
        "i": arguments.rows,
        "k": arguments.contracted,
        "j": arguments.middle,
        "l": arguments.columns,
    }
    graph = SymbolicGraph()
    for name, dimension in dimensions.items():
        role = IndexRole.BATCH if name == "b" else (
            IndexRole.CONTRACTED if name in ("k", "j") else IndexRole.FREE
        )
        graph.add_index(SymbolicIndex(name, dimension, role))
    graph.add_tensor(SymbolicTensor("A", ("b", "i", "k")))
    graph.add_tensor(SymbolicTensor("B", ("b", "k", "j")))
    graph.add_tensor(SymbolicTensor("C", ("b", "j", "l")))
    graph.add_operation(
        ContractionNode("result", ("A", "B", "C"), ("b", "i", "l"))
    )
    layouts = {
        name: TensorLayout.contiguous(graph.value_indices(name), dimensions)
        for name in graph.tensors
    }
    report = plan_batched_matrix_chain_layouts(
        graph,
        "result",
        input_layouts=layouts,
        required_output_layout=LayoutRequirement(
            LayoutKind.CONTIGUOUS, ("b", "l", "i")
        ),
        backend="numpy",
    )
    baseline = next(
        candidate for candidate in report.candidates
        if candidate.contraction_order == report.selected.contraction_order
        and candidate.decisions[0].action == "preserve-intermediate"
        and candidate.decisions[1].action == "materialize-output"
    )

    rng = np.random.default_rng(20260819)
    a = rng.normal(size=graph.value_shape("A")).astype(np.float32)
    b = rng.normal(size=graph.value_shape("B")).astype(np.float32)
    c = rng.normal(size=graph.value_shape("C")).astype(np.float32)
    if report.selected.contraction_order[0] == ("A", "B"):
        def materialized() -> np.ndarray:
            return np.matmul(np.matmul(a, b), c).transpose(0, 2, 1).copy()

        def fused() -> np.ndarray:
            intermediate = np.matmul(a, b)
            return np.einsum("bij,bjl->bli", intermediate, c)
    else:
        def materialized() -> np.ndarray:
            return np.matmul(a, np.matmul(b, c)).transpose(0, 2, 1).copy()

        def fused() -> np.ndarray:
            intermediate = np.matmul(b, c)
            return np.einsum("bik,bkl->bli", a, intermediate)

    expected = np.einsum("bik,bkj,bjl->bli", a, b, c)
    actual = fused()
    relative_error = float(
        np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30)
    )
    baseline_seconds = _measure(materialized, arguments.warmup, arguments.repeats)
    fused_seconds = _measure(fused, arguments.warmup, arguments.repeats)
    reduced_bytes = (
        baseline.estimated_layout_transformation_bytes
        - report.selected.estimated_layout_transformation_bytes
    )

    print(report.selection_reason)
    print(f"selected: {report.selected.candidate_id}")
    print(f"baseline estimated layout bytes: {baseline.estimated_layout_transformation_bytes}")
    print(
        "selected estimated layout bytes: "
        f"{report.selected.estimated_layout_transformation_bytes}"
    )
    print(f"estimated layout bytes avoided: {reduced_bytes}")
    print(f"materialized median seconds: {baseline_seconds:.9g}")
    print(f"fused median seconds: {fused_seconds:.9g}")
    print(f"relative error: {relative_error:.3e}")
    print("Timings are local measurements; planner byte values are analytical estimates.")


if __name__ == "__main__":
    main()
