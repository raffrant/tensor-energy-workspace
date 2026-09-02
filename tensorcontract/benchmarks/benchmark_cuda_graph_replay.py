"""Measure CUDA Graph launch submission and synchronized repeated runtime."""

from __future__ import annotations

import argparse

from tensorcontract.cuda_graph import (
    CUDAGraphCaptureError,
    CUDAGraphPolicy,
    benchmark_cuda_graph_replay,
    capture_execution_dag,
)
from tensorcontract.execution_dag import execute_execution_dag, lower_plan_to_execution_dag
from tensorcontract.symbolics import (
    ContractionNode,
    ElementwiseKind,
    ElementwiseNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def _fixed_plan(size: int):
    graph = SymbolicGraph(metadata={"repeated_fixed_shape": True})
    for name, role in (
        ("i", IndexRole.FREE),
        ("k", IndexRole.CONTRACTED),
        ("l", IndexRole.CONTRACTED),
        ("j", IndexRole.FREE),
    ):
        graph.add_index(SymbolicIndex(name, size, role))
    for name, indices in (
        ("A", ("i", "k")),
        ("B", ("k", "j")),
        ("C", ("i", "l")),
        ("D", ("l", "j")),
    ):
        graph.add_tensor(SymbolicTensor(name, indices, (size, size)))
    graph.add_operation(ContractionNode("left", ("A", "B"), ("i", "j")))
    graph.add_operation(ContractionNode("right", ("C", "D"), ("i", "j")))
    graph.add_operation(
        ElementwiseNode(
            "result", ("left", "right"), ("i", "j"), ElementwiseKind.ADD
        )
    )
    return plan_symbolic_contractions(graph)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=3)
    arguments = parser.parse_args()
    if arguments.size < 1 or arguments.repeats < 1 or arguments.warmup < 1:
        parser.error("size, repeats, and warmup must be positive")
    try:
        import torch
    except (ImportError, OSError) as error:
        print(f"CUDA Graph benchmark unavailable: PyTorch import failed: {error}")
        return
    if not torch.cuda.is_available():
        print("CUDA Graph benchmark unavailable: PyTorch CUDA is unavailable")
        return
    from tensorcontract.backends.torch import TorchBackend

    dag = lower_plan_to_execution_dag(_fixed_plan(arguments.size))
    generator = torch.Generator(device="cuda").manual_seed(20260819)
    bindings = {
        name: torch.randn(
            (arguments.size, arguments.size),
            device="cuda",
            dtype=torch.float32,
            generator=generator,
        )
        for name in ("A", "B", "C", "D")
    }
    backend = TorchBackend(device="cuda")

    def eager_runner():
        return execute_execution_dag(dag, backend, bindings)

    try:
        captured = capture_execution_dag(
            dag,
            bindings,
            policy=CUDAGraphPolicy(
                input_mode="direct",
                warmup_iterations=arguments.warmup,
            ),
        )
    except CUDAGraphCaptureError as error:
        print(f"CUDA Graph capture unavailable for this workload: {error}")
        return
    measurements = benchmark_cuda_graph_replay(
        captured,
        bindings,
        eager_runner,
        repeats=arguments.repeats,
    )
    expected = eager_runner().output()
    torch.cuda.synchronize()
    actual = captured.replay(bindings).output()
    torch.testing.assert_close(actual, expected)

    print("Workload: repeated fixed-shape two-matmul DAG with elementwise join")
    print(f"shape: {arguments.size}x{arguments.size}; dtype: float32; device: cuda")
    print(f"capture seconds: {captured.report.capture_time_seconds:.9g}")
    print(
        "eager host launch submission seconds/call: "
        f"{measurements.eager_launch_submission_seconds:.9g}"
    )
    print(
        "graph host launch submission seconds/call: "
        f"{measurements.graph_launch_submission_seconds:.9g}"
    )
    print(
        "eager synchronized end-to-end median seconds: "
        f"{measurements.eager_end_to_end_seconds:.9g}"
    )
    print(
        "graph synchronized end-to-end median seconds: "
        f"{measurements.graph_end_to_end_seconds:.9g}"
    )
    print(f"launch submission ratio: {measurements.launch_submission_ratio:.6g}x")
    print(f"end-to-end ratio: {measurements.end_to_end_ratio:.6g}x")
    print(f"beneficial for measured end-to-end workload: {measurements.beneficial}")
    print("This is a local fixed-shape measurement, not a general CUDA Graph gain.")
    print(captured.report.explain())


if __name__ == "__main__":
    main()
