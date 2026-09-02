"""Bridge simplestart Verilog activity traces to measured GPU workloads."""
from __future__ import annotations

import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .runner import run
from .vcd_metrics import analyze_vcd


def regenerate_wave(simplestart: str | Path) -> Path:
    """Build alu.sv with Verilator and regenerate wave.vcd."""
    root = Path(simplestart).resolve()
    subprocess.run(
        [
            "verilator", "--cc", "--exe", "--trace", "--build",
            "alu.sv", "sim_main.cpp",
        ],
        cwd=root, check=True,
    )
    subprocess.run([str(root / "obj_dir" / "Valu")], cwd=root, check=True)
    return root / "wave.vcd"


def execute(vcd_path: str | Path, device: str = "cuda", gpu_index: int = 0,
            interval_s: float = 0.05, size_mb: int = 512,
            trace_repetitions: int = 100) -> dict[str, Any]:
    vcd_path = Path(vcd_path).resolve()
    rtl = analyze_vcd(vcd_path)
    metrics, sampler = run(
        "waveform_alu",
        {
            "vcd_path": str(vcd_path), "size_mb": size_mb,
            "trace_repetitions": trace_repetitions,
        },
        device=device, gpu_index=gpu_index, sample_interval_s=interval_s,
    )
    metric_row = asdict(metrics)
    rtl_toggles = rtl["total_bit_toggles"]
    gpu_integer_ops = metrics.extra["integer_operations"]
    return {
        "rtl_source_model": {
            "vcd": str(vcd_path),
            "operation_sequence": rtl["alu_operations"],
            "rtl_bit_toggles_per_trace": rtl_toggles,
            "rtl_bit_toggles_per_time_unit": rtl["bit_toggles_per_time_unit"],
        },
        "gpu_replay": metric_row,
        "correlation_metrics": {
            "gpu_joules_per_rtl_trace": (
                metrics.energy_j / trace_repetitions
                if metrics.energy_j is not None and trace_repetitions else None
            ),
            "gpu_joules_per_rtl_bit_toggle": (
                metrics.energy_j / (rtl_toggles * trace_repetitions)
                if metrics.energy_j is not None and rtl_toggles and trace_repetitions else None
            ),
            "gpu_integer_ops_per_rtl_toggle": (
                gpu_integer_ops / (rtl_toggles * trace_repetitions)
                if rtl_toggles and trace_repetitions else None
            ),
        },
        "limitations": [
            "RTL toggles and GPU board energy describe different hardware implementations.",
            "The VCD defines operation mix/order; tensor size scales each 8-bit ALU event into GPU-parallel work.",
            "J/toggle is a correlation normalization, not the physical energy of an RTL transition.",
        ],
        "telemetry_samples": len(sampler.samples),
    }
