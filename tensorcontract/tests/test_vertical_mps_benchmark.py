"""CPU-only correctness and reporting tests for the Stage 19 workload."""

from __future__ import annotations

import numpy as np

from benchmarks.benchmark_vertical_mps import (
    REQUESTED_BACKENDS,
    BenchmarkConfig,
    build_vertical_workload,
    render_markdown,
    run_benchmark,
)
from tensorcontract.backend import execute_numpy
from tensorcontract.planner import PlanConstraints, plan_contraction


def test_four_site_mps_energy_matches_exact_diagonalization() -> None:
    workload = build_vertical_workload("complex128")
    plan = plan_contraction(
        workload.network,
        PlanConstraints(precision_bytes=16, memory_budget_bytes=128 * 1024),
    ).selected

    actual = complex(execute_numpy(workload.network, plan).item())

    assert workload.mps_bond_dimensions == (2, 4, 2)
    assert abs(actual.imag) < 1e-14
    assert abs(actual.real - workload.reference_energy) < 1e-12


def test_memory_slicing_preserves_the_mps_observable() -> None:
    workload = build_vertical_workload("complex64")
    ordinary = plan_contraction(
        workload.network,
        PlanConstraints(precision_bytes=8),
    ).selected
    sliced = plan_contraction(
        workload.network,
        PlanConstraints(precision_bytes=8, memory_budget_bytes=2_000),
    ).selected

    assert sliced.slicing_indices
    assert sliced.estimated_peak_memory_before_slicing > 2_000
    assert sliced.estimated_peak_memory_after_slicing <= 2_000
    assert np.allclose(
        execute_numpy(workload.network, sliced),
        execute_numpy(workload.network, ordinary),
        rtol=2e-6,
        atol=2e-6,
    )


def test_vertical_report_never_silently_omits_a_requested_backend() -> None:
    report = run_benchmark(
        BenchmarkConfig(
            device="cpu",
            warmup=0,
            repeats=1,
            cotengra_repeats=1,
        )
    )
    rows = {row["backend_id"]: row for row in report["measurements"]}

    assert set(REQUESTED_BACKENDS) <= rows.keys()
    assert all(row["status"] in {"measured", "unavailable", "unsupported", "failed"} for row in rows.values())
    assert rows["tensorcontract_numpy"]["status"] == "measured"
    assert rows["tensorcontract_numpy"]["meets_accuracy_target"] is True
    assert report["planning"]["peak_memory_after_slicing_bytes"] <= report["planning"]["memory_budget_bytes"]
    assert report["execution_trace"] is None or report["execution_trace"]["validation"]["passed"]

    markdown = render_markdown(report)
    assert "wins" in markdown or "loses" in markdown or "inconclusive" in markdown
    for backend_id in REQUESTED_BACKENDS:
        assert rows[backend_id]["reason"] or rows[backend_id]["status"] == "measured"

