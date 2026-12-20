"""Reusable, lifecycle-aware GPU energy measurement.

Only ``execute`` is inside the measured boundary. Callers are responsible for
prepare/allocation, compilation, warm-up, and validation in that order.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Generic, Optional, TypeVar

from . import nvml_utils as nv
from .telemetry import TelemetrySampler

T = TypeVar("T")


@dataclass(frozen=True)
class EnergyMeasurement:
    energy_j: Optional[float]
    method: str
    valid: bool
    duration_s: float
    sample_count: int
    fallback_reason: Optional[str] = None


@dataclass
class MeasuredExecution(Generic[T]):
    value: T
    measurement: EnergyMeasurement
    sampler: TelemetrySampler


def measure_execution(
    execute: Callable[[], T],
    synchronize: Callable[[], None],
    *,
    gpu_index: int = 0,
    sample_interval_s: float = 0.1,
    sampler_factory: Callable[..., TelemetrySampler] = TelemetrySampler,
    total_energy_reader: Callable[[int], Optional[float]] = nv.total_energy_joules,
    clock: Callable[[], float] = time.perf_counter,
    isolate_counter: bool = False,
) -> MeasuredExecution[T]:
    """Measure one already-prepared execution region.

    NVML's cumulative energy counter is primary. Power-sample integration is
    retained for telemetry and used only when the counter is unsupported or
    unusable. In isolated mode, a readable starting counter disables concurrent
    polling. A failed ending counter invalidates the run without executing twice.
    """
    sampler = sampler_factory(index=gpu_index, interval_s=sample_interval_s)
    synchronize()
    start_total = total_energy_reader(gpu_index)
    polling = not isolate_counter or start_total is None
    if polling:
        sampler.start()
    start = clock()
    try:
        value = execute()
    finally:
        try:
            # A failed execution may still have enqueued CUDA work.
            synchronize()
            end = clock()
            end_total = total_energy_reader(gpu_index)
        finally:
            if polling:
                sampler.stop()

    duration = max(0.0, end - start)
    count_fn = getattr(sampler, "valid_power_sample_count", None)
    sample_count = count_fn() if count_fn is not None else sum(
        sample.power_w > 0.0 for sample in sampler.samples
    )
    fallback_reason: Optional[str] = None

    if start_total is not None and end_total is not None:
        counter_energy = end_total - start_total
        if math.isfinite(counter_energy) and counter_energy > 0.0 and duration > 0:
            result = EnergyMeasurement(counter_energy, "nvml_total_energy", True,
                                       duration, sample_count)
            return MeasuredExecution(value, result, sampler)
        fallback_reason = "NVML total-energy delta was not positive"
    else:
        fallback_reason = "NVML total-energy counter unsupported or unavailable"

    if not polling:
        result = EnergyMeasurement(None, "unavailable", False, duration, 0,
                                   "isolated energy counter failed or reset")
        return MeasuredExecution(value, result, sampler)
    if hasattr(sampler, "power_window"):
        integrated, sample_count = sampler.power_window(start, end)
    else:
        integrated = sampler.integrated_energy_joules()
    if integrated is not None and 0 < integrated < math.inf and duration > 0:
        result = EnergyMeasurement(integrated, "power_sample_integration", True,
                                   duration, sample_count, fallback_reason)
    else:
        reason = "fewer than two valid power samples" if sample_count < 2 else "inadequate power coverage or nonpositive energy"
        result = EnergyMeasurement(None, "unavailable", False, duration,
                                   sample_count, f"{fallback_reason}; {reason}")
    return MeasuredExecution(value, result, sampler)
