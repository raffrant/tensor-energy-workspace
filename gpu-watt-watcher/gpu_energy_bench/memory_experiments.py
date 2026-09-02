"""Experiment matrix and roofline-style analysis for data movement."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .runner import run


def default_experiments(size_mb: int = 512, repetitions: int = 50,
                        matmul_size: int = 4096,
                        matmul_repetitions: int = 20) -> list[dict[str, Any]]:
    common = {"size_mb": size_mb, "repetitions": repetitions, "dtype": "float32"}
    return [
        {"name": "contiguous_copy", "kernel": "memory_copy", "params": dict(common)},
        {"name": "strided_4", "kernel": "strided_read", "params": {**common, "stride": 4}},
        {"name": "strided_16", "kernel": "strided_read", "params": {**common, "stride": 16}},
        {"name": "strided_64", "kernel": "strided_read", "params": {**common, "stride": 64}},
        {"name": "addcmul_unfused", "kernel": "addcmul", "params": {**common, "fused": False}},
        {"name": "addcmul_fused", "kernel": "addcmul", "params": {**common, "fused": True}},
        {
            "name": "compute_reference_matmul", "kernel": "matmul",
            "params": {
                "size": matmul_size, "repetitions": matmul_repetitions,
                "dtype": "float32",
            },
        },
    ]


def execute(device: str = "cuda", gpu_index: int = 0, interval_s: float = 0.05,
            size_mb: int = 512, repetitions: int = 50,
            matmul_size: int = 4096,
            matmul_repetitions: int = 20) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for experiment in default_experiments(
        size_mb, repetitions, matmul_size, matmul_repetitions
    ):
        metrics, sampler = run(
            experiment["kernel"], experiment["params"], device=device,
            gpu_index=gpu_index, sample_interval_s=interval_s,
        )
        row = asdict(metrics)
        row["name"] = experiment["name"]
        row["telemetry_samples"] = len(sampler.samples)
        rows.append(row)

    by_name = {row["name"]: row for row in rows}
    copy_bw = by_name["contiguous_copy"]["extra"]["bandwidth_gbps"]
    fused = by_name["addcmul_fused"]
    unfused = by_name["addcmul_unfused"]
    compute_gflops = by_name["compute_reference_matmul"]["gflops_per_s"]
    ridge_flop_per_byte = compute_gflops / max(copy_bw, 1e-12)
    fused_intensity = fused["extra"]["arithmetic_intensity_flop_per_byte"]
    stride_penalties = {
        name: copy_bw / max(by_name[name]["extra"]["bandwidth_gbps"], 1e-12)
        for name in ("strided_4", "strided_16", "strided_64")
    }
    return {
        "results": rows,
        "analysis": {
            "peak_measured_copy_bandwidth_gbps": copy_bw,
            "measured_compute_reference_gflops": compute_gflops,
            "roofline_ridge_flop_per_byte": ridge_flop_per_byte,
            "addcmul_arithmetic_intensity_flop_per_byte": fused_intensity,
            "addcmul_bottleneck": (
                "memory_bandwidth" if fused_intensity < ridge_flop_per_byte else "compute"
            ),
            "distance_below_ridge": ridge_flop_per_byte / max(fused_intensity, 1e-12),
            "stride_slowdown_vs_contiguous": stride_penalties,
            "fusion_speedup": unfused["elapsed_s"] / fused["elapsed_s"],
            "fusion_energy_reduction_fraction": (
                1.0 - fused["energy_j"] / unfused["energy_j"]
                if unfused["energy_j"] is not None and fused["energy_j"] is not None
                and unfused["energy_j"] > 0 else None
            ),
            "interpretation": (
                "The measured compute/bandwidth ratio defines this GPU's empirical roofline "
                "ridge point. Arithmetic intensity below it is bandwidth-bound. Stride slowdowns indicate "
                "lost coalescing/cache-line efficiency; fusion gains quantify avoided data movement."
            ),
        },
    }
