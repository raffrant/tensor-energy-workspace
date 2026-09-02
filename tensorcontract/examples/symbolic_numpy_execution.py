"""Materialize SymPy expressions and execute their contraction with NumPy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import sympy as sp

from tensorcontract.backends import NumPyBackend, execute_with_trace
from tensorcontract.liveness import analyze_plan_liveness
from tensorcontract.symbolics import (
    CompiledPlanArtifact,
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trace",
        type=Path,
        help="write a stable JSON execution trace to this path",
    )
    parser.add_argument(
        "--plan",
        type=Path,
        help="write the compiled plan and its explanation as stable JSON",
    )
    parser.add_argument(
        "--liveness",
        action="store_true",
        help="print intermediate lifetimes and legal buffer-reuse opportunities",
    )
    parser.add_argument(
        "--buffer-pool",
        action="store_true",
        help="execute through the analysis-driven NumPy reusable buffer pool",
    )
    arguments = parser.parse_args()
    if arguments.trace is not None and arguments.buffer_pool:
        parser.error("--trace and --buffer-pool are separate execution modes")

    row, inner, column = sp.symbols("row inner column", real=True)
    left_expression = 1 + row + 2 * inner
    right_expression = 1 + inner * column

    row_values = np.arange(2, dtype=np.float64)
    inner_values = np.arange(3, dtype=np.float64)
    column_values = np.arange(4, dtype=np.float64)
    left_function = sp.lambdify((row, inner), left_expression, modules="numpy")
    right_function = sp.lambdify((inner, column), right_expression, modules="numpy")
    left = np.asarray(left_function(row_values[:, None], inner_values[None, :]))
    right = np.asarray(right_function(inner_values[:, None], column_values[None, :]))

    graph = SymbolicGraph(metadata={"source": "SymPy expressions"})
    graph.add_index(SymbolicIndex("row", 2, IndexRole.FREE))
    graph.add_index(SymbolicIndex("inner", 3, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("column", 4, IndexRole.FREE))
    graph.add_tensor(SymbolicTensor("left", ("row", "inner"), (2, 3)))
    graph.add_tensor(SymbolicTensor("right", ("inner", "column"), (3, 4)))
    graph.add_operation(
        ContractionNode("result", ("left", "right"), ("row", "column"))
    )

    reference = np.einsum("ri,ic->rc", left, right)
    backend = NumPyBackend()
    plan = (
        None
        if (
            arguments.trace is None
            and arguments.plan is None
            and not arguments.liveness
            and not arguments.buffer_pool
        )
        else plan_symbolic_contractions(graph)
    )
    pooled_execution = None
    if arguments.buffer_pool:
        assert plan is not None
        pooled_execution = backend.execute_plan_with_pool(
            plan, {"left": left, "right": right}
        )
        result = pooled_execution.value
    elif arguments.trace is None:
        result = backend.execute(graph, {"left": left, "right": right})
    else:
        assert plan is not None
        execution = execute_with_trace(
            backend,
            plan,
            {"left": left, "right": right},
            reference=reference,
            reference_name='numpy.einsum("ri,ic->rc")',
            metadata={"example": "symbolic_numpy_execution"},
        )
        result = execution.value
        execution.trace.write_json(arguments.trace)
    artifact = None
    if arguments.plan is not None:
        assert plan is not None
        artifact = CompiledPlanArtifact.from_plan(
            plan,
            selected_backend="numpy",
            backend_selection_reason="NumPy is the configured correctness backend",
            layouts={"left": "c-contiguous", "right": "c-contiguous"},
            dtype_policy={
                "policy": "fixed-width",
                "precision_bytes": left.dtype.itemsize,
                "dtype": str(left.dtype),
            },
            numerical_tolerance=1e-7,
            device_metadata={"device": "cpu"},
        )
        artifact.write_json(arguments.plan)
    print("left expression:", left_expression)
    print("right expression:", right_expression)
    print(graph.debug_string())
    print("result:\n", result)
    print("matches NumPy reference:", np.allclose(result, reference))
    if arguments.trace is not None:
        print("execution trace:", arguments.trace)
    if artifact is not None:
        print("compiled plan:", arguments.plan)
        print(artifact.explain())
    if arguments.liveness:
        assert plan is not None
        print(analyze_plan_liveness(plan).report())
    if pooled_execution is not None:
        print("buffer pool statistics:", pooled_execution.statistics)


if __name__ == "__main__":
    main()
