"""Run the deterministic Stage 20 feedback loop on a matrix chain."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tensorcontract.backends import get_backend
from tensorcontract.numerics import NumericalPolicy
from tensorcontract.planner import HardwareProfile
from tensorcontract.profile_guided import (
    ProfileGuidedCache,
    ProfileGuidedPolicy,
    ProfileGuidedReplanner,
)
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicPlannerOptions,
    SymbolicTensor,
)


def build_chain() -> tuple[SymbolicGraph, dict[str, np.ndarray], np.ndarray]:
    """Build a chain where input order materializes a large intermediate."""
    graph = SymbolicGraph(metadata={"example": "profile-guided-matrix-chain"})
    for name, extent, role in (
        ("i", 100, IndexRole.FREE),
        ("a", 2, IndexRole.CONTRACTED),
        ("b", 100, IndexRole.CONTRACTED),
        ("j", 2, IndexRole.FREE),
    ):
        graph.add_index(SymbolicIndex(name, extent, role))
    layout = {"layout": "c-contiguous"}
    graph.add_tensor(SymbolicTensor("A", ("i", "a"), (100, 2), layout))
    graph.add_tensor(SymbolicTensor("B", ("a", "b"), (2, 100), layout))
    graph.add_tensor(SymbolicTensor("C", ("b", "j"), (100, 2), layout))
    graph.add_operation(
        ContractionNode("result", ("A", "B", "C"), ("i", "j"), layout)
    )
    rng = np.random.default_rng(20)
    bindings = {
        name: np.ascontiguousarray(rng.normal(size=graph.value_shape(name)))
        for name in graph.tensors
    }
    reference = np.einsum(
        "ia,ab,bj->ij", bindings["A"], bindings["B"], bindings["C"]
    )
    return graph, bindings, reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=Path("profiles/profile-guided-example.json")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("profiles/profile-guided-report.json")
    )
    parser.add_argument("--repeats", type=int, default=5)
    arguments = parser.parse_args()

    graph, bindings, reference = build_chain()
    options = SymbolicPlannerOptions(
        strategy="input-order",
        precision_bytes=8,
        device_profile=HardwareProfile(
            name="local-cpu-screening-profile",
            bandwidth_bytes_s=50e9,
            peak_flops_s=200e9,
        ),
        numerical_policy=NumericalPolicy(
            storage_dtype="float64",
            accumulation_dtype="float64",
            maximum_relative_error=1e-12,
            deterministic=True,
        ),
    )
    controller = ProfileGuidedReplanner(
        get_backend("numpy"),
        options=options,
        policy=ProfileGuidedPolicy(
            warmup=1,
            repeats=arguments.repeats,
            minimum_expected_relative_improvement=0.05,
            minimum_measured_relative_improvement=0.02,
            memory_budget_bytes=100_000,
        ),
        cache=ProfileGuidedCache(arguments.cache),
    )
    result = controller.run(graph, bindings, reference=reference)
    result.write_json(arguments.report)

    print(f"selected strategy: {result.selected_strategy}")
    print(f"initial median: {result.initial.observation.median_seconds:.9g} s")
    if result.candidate is not None:
        print(f"candidate median: {result.candidate.observation.median_seconds:.9g} s")
    print(f"bottleneck: {result.bottleneck.operation}")
    print(f"decision: {result.reason}")
    print(f"cache: {arguments.cache}")
    print(f"report: {arguments.report}")


if __name__ == "__main__":
    main()
