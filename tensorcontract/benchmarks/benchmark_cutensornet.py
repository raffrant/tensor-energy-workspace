"""Compare a TensorContract pairwise plan with cuTensorNet's optimizer.

Requires a working NVIDIA driver plus ``tensorcontract[torch,cutensornet]``.
The benchmark reports local measurements only and makes no performance claim.
"""

from __future__ import annotations

import argparse
import statistics
from time import perf_counter

import numpy as np

from tensorcontract.backends import ExecutionTrace, execute_with_trace, get_backend
from tensorcontract.backends.trace import record_validation
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def build_graph(size: int) -> SymbolicGraph:
    graph = SymbolicGraph(metadata={"benchmark": "cutensornet-matrix-chain"})
    for name, role in (
        ("i", IndexRole.FREE),
        ("k", IndexRole.CONTRACTED),
        ("j", IndexRole.CONTRACTED),
        ("l", IndexRole.FREE),
    ):
        graph.add_index(SymbolicIndex(name, size, role))
    graph.add_tensor(SymbolicTensor("A", ("i", "k"), (size, size)))
    graph.add_tensor(SymbolicTensor("B", ("k", "j"), (size, size)))
    graph.add_tensor(SymbolicTensor("C", ("j", "l"), (size, size)))
    graph.add_operation(ContractionNode("result", ("A", "B", "C"), ("i", "l")))
    return graph


def median_seconds(call, repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        call()
    samples = []
    for _ in range(repeats):
        started = perf_counter()
        call()
        samples.append(perf_counter() - started)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--memory-limit", default="1 GiB")
    parser.add_argument("--trace")
    arguments = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run where nvidia-smi and PyTorch CUDA work")
    graph = build_graph(arguments.size)
    plan = plan_symbolic_contractions(graph)
    rng = np.random.default_rng(1601)
    numpy_bindings = {
        name: rng.normal(size=tensor.shape).astype(np.float32)
        for name, tensor in graph.tensors.items()
    }
    torch_bindings = {
        name: torch.as_tensor(value, device="cuda")
        for name, value in numpy_bindings.items()
    }
    reference = np.einsum(
        "ik,kj,jl->il", numpy_bindings["A"], numpy_bindings["B"], numpy_bindings["C"]
    )
    torch_backend = get_backend("torch", device="cuda")
    cutn_backend = get_backend(
        "cutensornet", memory_limit=arguments.memory_limit, blocking=True
    )

    torch_execution = execute_with_trace(
        torch_backend, plan, torch_bindings, reference=reference,
        relative_tolerance=2e-4, absolute_tolerance=2e-4,
    )
    cutn_trace = ExecutionTrace.start(
        cutn_backend.name,
        metadata={
            "comparison_role": "cuTensorNet native optimizer",
            "tensorcontract_plan_strategy": plan.strategy,
            "tensorcontract_plan_steps": len(plan.steps),
            "tensorcontract_plan_estimated_flops": plan.cost.total_flops,
        },
    )
    cutn_result = cutn_backend.execute(graph, torch_bindings, trace=cutn_trace)
    record_validation(
        cutn_trace,
        cutn_result,
        reference,
        reference_name="numpy.einsum",
        relative_tolerance=2e-4,
        absolute_tolerance=2e-4,
    )
    cutn_trace.finish()
    torch.cuda.synchronize()
    torch_seconds = median_seconds(
        lambda: (torch_backend.execute(plan.graph, torch_bindings), torch.cuda.synchronize()),
        arguments.repeats,
        arguments.warmup,
    )
    cutn_seconds = median_seconds(
        lambda: (cutn_backend.execute(graph, torch_bindings), torch.cuda.synchronize()),
        arguments.repeats,
        arguments.warmup,
    )

    print(f"workload: three {arguments.size}x{arguments.size} float32 tensors")
    print(f"timing: {arguments.warmup} warmups, median of {arguments.repeats} runs")
    print(f"TensorContract strategy: {plan.strategy}; steps: {len(plan.steps)}")
    print(f"TensorContract/PyTorch CUDA median: {torch_seconds:.6f} s")
    print(f"cuTensorNet optimizer median: {cutn_seconds:.6f} s")
    print(f"TensorContract validation: {torch_execution.trace.validation}")
    print(f"cuTensorNet validation: {cutn_trace.validation}")
    print("cuTensorNet optimizer reports:")
    for report in cutn_backend.optimizer_reports.values():
        print(report.to_dict())
    if arguments.trace:
        cutn_trace.write_json(arguments.trace)
        print(f"cuTensorNet trace: {arguments.trace}")


if __name__ == "__main__":
    main()
