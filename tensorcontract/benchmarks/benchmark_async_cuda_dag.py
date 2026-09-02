"""Cold/warm comparison for an execution DAG with two independent branches."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from tensorcontract.async_cuda import AsyncCUDAScheduler, build_async_schedule
from tensorcontract.execution_dag import execute_execution_dag, lower_plan_to_execution_dag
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


def _plan(size: int):
    graph = SymbolicGraph(metadata={"benchmark": "independent-cuda-branches"})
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--warm-repeats", type=int, default=10)
    parser.add_argument("--trace", type=Path)
    arguments = parser.parse_args()
    if arguments.size < 1 or arguments.warm_repeats < 1:
        parser.error("size and warm-repeats must be positive")

    try:
        import torch
    except (ImportError, OSError) as error:
        print(f"CUDA asynchronous benchmark unavailable: PyTorch import failed: {error}")
        return
    if not torch.cuda.is_available():
        print("CUDA asynchronous benchmark unavailable: PyTorch CUDA is unavailable")
        return
    from tensorcontract.backends.torch import TorchBackend

    dag = lower_plan_to_execution_dag(_plan(arguments.size))
    static_schedule = build_async_schedule(dag, compute_streams=2, use_copy_stream=True)
    if not static_schedule.has_exploitable_parallelism:
        raise RuntimeError(
            "benchmark refused: workload has no dependency-independent operations"
        )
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
    scheduler = AsyncCUDAScheduler()

    def single_stream() -> object:
        result = execute_execution_dag(dag, backend, bindings)
        torch.cuda.synchronize()
        return result

    def asynchronous() -> object:
        return scheduler.execute(dag, bindings)

    torch.cuda.synchronize()
    started = perf_counter()
    single_cold_result = single_stream()
    single_cold = perf_counter() - started
    started = perf_counter()
    async_cold_execution = asynchronous()
    async_cold = perf_counter() - started
    torch.testing.assert_close(
        async_cold_execution.result.output(), single_cold_result.output()
    )

    single_samples: list[float] = []
    async_samples: list[float] = []
    representative = async_cold_execution
    for _ in range(arguments.warm_repeats):
        started = perf_counter()
        single_stream()
        single_samples.append(perf_counter() - started)
        started = perf_counter()
        representative = asynchronous()
        async_samples.append(perf_counter() - started)
    single_warm = median(single_samples)
    async_warm = median(async_samples)
    ratio = single_warm / async_warm
    outcome = (
        "asynchronous path faster in this local run"
        if ratio > 1.0
        else "asynchronous overhead dominates in this local run"
    )

    print("Workload: two independent matrix contractions and transpose copies, then join")
    print(f"matrix size: {arguments.size}")
    print(f"independent operation pairs: {len(static_schedule.independent_operation_pairs)}")
    print(f"single-stream cold seconds: {single_cold:.9g}")
    print(f"asynchronous cold seconds: {async_cold:.9g}")
    print(f"single-stream warm median seconds: {single_warm:.9g}")
    print(f"asynchronous warm median seconds: {async_warm:.9g}")
    print(f"single/async warm ratio: {ratio:.6g}x; {outcome}")
    print("Stream priority is a hint only and is not used for correctness.")
    print("This is a local measurement, not a general asynchronous speedup claim.")
    if arguments.trace is not None:
        representative.trace.write_json(arguments.trace)
        print(f"trace: {arguments.trace}")


if __name__ == "__main__":
    main()
