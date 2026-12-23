"""Benchmark harness — glues kernel + telemetry + metrics together.

This is the single entry point used by the Streamlit app and (optionally) by
CLI scripts. It guarantees that allocation and warm-up precede the measured
region, CUDA is synchronized at both boundaries, and metrics are returned in a
consistent shape so the test registry can evaluate thresholds uniformly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from . import kernels, nvml_utils as nv
from .telemetry import TelemetrySampler
from .measurement import EnergyMeasurement, measure_execution
from .information_metrics import tensor_information


@dataclass
class RunMetrics:
    kernel: str
    params: dict[str, Any]
    elapsed_s: float
    gflops_per_s: float
    total_gflops: float
    energy_j: Optional[float]
    energy_per_gflop: Optional[float]
    avg_power_w: Optional[float]
    max_power_w: Optional[float]
    max_temp_c: Optional[float]
    avg_util_gpu: Optional[float]
    repetitions: int
    # ---- useful-work accounting -----------------------------------------
    workload_type: str = "microbenchmark"
    work_unit: str = "gflops"
    work_amount: float = 0.0
    throughput_per_s: float = 0.0
    energy_per_work_unit: Optional[float] = None
    latency_mean_ms: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    checksum: float | None = None
    samples_csv: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["params"] = str(self.params)
        d["extra"] = str(self.extra)
        return d


def run(kernel_name: str, params: dict[str, Any], device: str = "cuda",
        sample_interval_s: float = 0.1, gpu_index: int = 0, *, isolated: bool = False) -> tuple[RunMetrics, TelemetrySampler]:
    fn = kernels.get(kernel_name)

    captured: list[tuple[EnergyMeasurement, TelemetrySampler]] = []

    temperatures = []

    def boundary_temperature():
        if isolated:
            value = nv._safe(lambda: nv.pynvml.nvmlDeviceGetTemperature(
                nv.get_handle(gpu_index), nv.pynvml.NVML_TEMPERATURE_GPU))
            if value is not None and value > 0:
                temperatures.append(value)

    def measure(operation, synchronize):
        if not device.startswith("cuda"):
            synchronize()
            start = time.perf_counter()
            value = operation()
            synchronize()
            duration = time.perf_counter()-start
            captured.append((EnergyMeasurement(None, "unavailable", False, duration, 0,
                                               "non-CUDA execution"), TelemetrySampler()))
            return value, duration
        boundary_temperature()
        measured = measure_execution(
            operation, synchronize, gpu_index=gpu_index,
            sample_interval_s=sample_interval_s, isolate_counter=isolated,
            # Live charts require polling. Never pair them with a cumulative delta.
            total_energy_reader=nv.total_energy_joules if isolated else (lambda _: None),
        )
        boundary_temperature()
        captured.append((measured.measurement, measured.sampler))
        return measured.value, measured.measurement.duration_s

    # Built-ins allocate/prepare, trigger lazy compilation during warm-up,
    # execute here, then validate/checksum only after this callback returns.
    result = fn(device=device, _measure=measure, **params)
    if len(captured) != 1:
        raise RuntimeError("Kernel did not provide exactly one measured execution region")
    measurement, sampler = captured[0]

    if result.output_sample is not None:
        result.extra.update(tensor_information(result.output_sample))
        result.output_sample = None

    energy_j = measurement.energy_j
    total_gflops = result.flops / 1e9
    energy_per_gflop = (energy_j / total_gflops) if energy_j is not None and total_gflops > 0 else None
    energy_per_work_unit = (energy_j / result.work_amount) if energy_j is not None and result.work_amount > 0 else None

    sampled_temps = [s.temp_c for s in sampler.samples if s.temp_c > 0]
    metrics = RunMetrics(
        kernel=kernel_name,
        params=params,
        elapsed_s=result.elapsed_s,
        gflops_per_s=result.gflops_per_s,
        total_gflops=total_gflops,
        energy_j=energy_j,
        energy_per_gflop=energy_per_gflop,
        avg_power_w=(energy_j/measurement.duration_s if energy_j is not None else None),
        max_power_w=sampler.max_power_w() if sampler.samples else None,
        max_temp_c=max(temperatures+sampled_temps, default=None),
        avg_util_gpu=sampler.avg_util_gpu() if sampler.samples else None,
        repetitions=result.repetitions,
        workload_type=result.workload_type,
        work_unit=result.work_unit,
        work_amount=result.work_amount,
        throughput_per_s=result.throughput_per_s,
        energy_per_work_unit=energy_per_work_unit,
        latency_mean_ms=result.latency_mean_ms,
        latency_p95_ms=result.latency_p95_ms,
        checksum=result.checksum,
        extra=result.extra,
    )
    metrics.extra.update({
        "measurement_method": measurement.method,
        "isolated_counter_requested": isolated,
        "temperature_coverage": ("sampled" if sampled_temps else
                                 "boundaries_only" if temperatures else "unavailable"),
        "energy_measurement_valid": measurement.valid,
        "measurement_duration_s": measurement.duration_s,
        "measurement_sample_count": measurement.sample_count,
        "measurement_fallback_reason": (measurement.fallback_reason if isolated or not device.startswith("cuda")
                                        else "live telemetry uses sampled power only"),
        "measurement_phases": ["prepare", "compile", "warmup", "execute", "validate"],
        "telemetry_samples": len(sampler.samples),
        "telemetry_span_s": sampler.samples[-1].t - sampler.samples[0].t
        if len(sampler.samples) >= 2 else 0.0,
    })
    return metrics, sampler
