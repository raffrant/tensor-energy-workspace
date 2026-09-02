"""Versioned device calibration profiles with an analytical CPU-safe path."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .planner import HardwareProfile


DEVICE_PROFILE_SCHEMA = "tensorcontract.device_profile"
DEVICE_PROFILE_SCHEMA_VERSION = 1
DEVICE_PROFILE_VERSION = "1.0"


class DeviceProfileError(ValueError):
    """Raised for invalid or incompatible calibration profiles."""


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride = 1
    result: list[int] = []
    for dimension in reversed(shape):
        result.append(stride)
        stride *= dimension
    return tuple(reversed(result))


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    """One operation/shape calibration point or analytical placeholder."""

    operation_family: str
    dtype: str
    shapes: tuple[tuple[int, ...], ...]
    strides: tuple[tuple[int, ...], ...]
    measured_latency_seconds: float | None
    measured_bandwidth_bytes_per_second: float | None
    benchmark_timestamp: str
    sample_count: int
    analytical_latency_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.operation_family or not self.dtype or not self.benchmark_timestamp:
            raise DeviceProfileError("calibration records require family, dtype, and timestamp")
        if len(self.shapes) != len(self.strides) or not self.shapes:
            raise DeviceProfileError("calibration shapes and strides must be nonempty and aligned")
        if any(len(shape) != len(stride) for shape, stride in zip(self.shapes, self.strides)):
            raise DeviceProfileError("every calibration shape requires one stride per axis")
        if any(dimension < 1 for shape in self.shapes for dimension in shape):
            raise DeviceProfileError("calibration shapes must be positive")
        optional_positive = (
            self.measured_latency_seconds,
            self.measured_bandwidth_bytes_per_second,
            self.analytical_latency_seconds,
        )
        if any(value is not None and value <= 0.0 for value in optional_positive):
            raise DeviceProfileError("calibration timing and bandwidth values must be positive")
        if self.sample_count < 0:
            raise DeviceProfileError("sample_count must be nonnegative")
        if self.measured_latency_seconds is None and self.sample_count != 0:
            raise DeviceProfileError("uncalibrated records must have sample_count zero")

    @property
    def calibrated(self) -> bool:
        return self.measured_latency_seconds is not None

    @property
    def record_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class DeviceCalibrationProfile:
    """Portable calibration data plus explicit analytical fallback rates."""

    gpu_name: str | None
    compute_capability: str | None
    cuda_version: str | None
    library_versions: dict[str, str]
    records: tuple[CalibrationRecord, ...]
    fallback_hardware: HardwareProfile
    generated_at: str
    generation_mode: str
    metadata: dict[str, Any]
    profile_version: str = DEVICE_PROFILE_VERSION

    def __post_init__(self) -> None:
        if not self.generated_at or self.generation_mode not in (
            "cuda-calibrated",
            "analytical-only",
        ):
            raise DeviceProfileError("device profile generation metadata is invalid")
        if self.profile_version != DEVICE_PROFILE_VERSION:
            raise DeviceProfileError(f"unsupported device profile version {self.profile_version!r}")
        if self.generation_mode == "cuda-calibrated" and not any(
            record.calibrated for record in self.records
        ):
            raise DeviceProfileError("a calibrated profile requires measured records")

    @property
    def calibrated(self) -> bool:
        return any(record.calibrated for record in self.records)

    @property
    def device(self) -> str:
        return self.fallback_hardware.device

    @property
    def peak_flops_s(self) -> float:
        return self.fallback_hardware.peak_flops_s

    @property
    def bandwidth_bytes_s(self) -> float:
        return self.fallback_hardware.bandwidth_bytes_s

    @property
    def host_device_bandwidth_bytes_s(self) -> float | None:
        return self.fallback_hardware.host_device_bandwidth_bytes_s

    @property
    def layout_bandwidth_bytes_s(self) -> float | None:
        return self.fallback_hardware.layout_bandwidth_bytes_s

    @property
    def kernel_launch_overhead_s(self) -> float:
        return self.fallback_hardware.kernel_launch_overhead_s

    def find_record(
        self,
        *,
        operation_family: str,
        dtype: str,
        shapes: tuple[tuple[int, ...], ...],
        strides: tuple[tuple[int, ...], ...],
    ) -> CalibrationRecord | None:
        for record in self.records:
            if (
                record.calibrated
                and record.operation_family == operation_family
                and record.dtype == dtype
                and record.shapes == shapes
                and record.strides == strides
            ):
                return record
        return None

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_name": DEVICE_PROFILE_SCHEMA,
            "schema_version": DEVICE_PROFILE_SCHEMA_VERSION,
            "profile_version": self.profile_version,
            "gpu_name": self.gpu_name,
            "compute_capability": self.compute_capability,
            "cuda_version": self.cuda_version,
            "library_versions": dict(sorted(self.library_versions.items())),
            "records": [asdict(record) for record in self.records],
            "fallback_hardware": asdict(self.fallback_hardware),
            "generated_at": self.generated_at,
            "generation_mode": self.generation_mode,
            "metadata": self.metadata,
        }

    @property
    def stable_hash(self) -> str:
        payload = json.dumps(
            self._payload(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "stable_hash": self.stable_hash}

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def write_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return output

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DeviceCalibrationProfile":
        if value.get("schema_name") != DEVICE_PROFILE_SCHEMA:
            raise DeviceProfileError(f"unsupported device profile schema {value.get('schema_name')!r}")
        if value.get("schema_version") != DEVICE_PROFILE_SCHEMA_VERSION:
            raise DeviceProfileError(
                f"unsupported device profile schema version {value.get('schema_version')!r}"
            )
        profile = cls(
            gpu_name=value.get("gpu_name"),
            compute_capability=value.get("compute_capability"),
            cuda_version=value.get("cuda_version"),
            library_versions={str(key): str(item) for key, item in value["library_versions"].items()},
            records=tuple(
                CalibrationRecord(
                    operation_family=str(record["operation_family"]),
                    dtype=str(record["dtype"]),
                    shapes=tuple(tuple(int(x) for x in shape) for shape in record["shapes"]),
                    strides=tuple(tuple(int(x) for x in stride) for stride in record["strides"]),
                    measured_latency_seconds=record.get("measured_latency_seconds"),
                    measured_bandwidth_bytes_per_second=record.get(
                        "measured_bandwidth_bytes_per_second"
                    ),
                    benchmark_timestamp=str(record["benchmark_timestamp"]),
                    sample_count=int(record["sample_count"]),
                    analytical_latency_seconds=record.get("analytical_latency_seconds"),
                )
                for record in value["records"]
            ),
            fallback_hardware=HardwareProfile(
                **{
                    field.name: value["fallback_hardware"][field.name]
                    for field in fields(HardwareProfile)
                }
            ),
            generated_at=str(value["generated_at"]),
            generation_mode=str(value["generation_mode"]),
            metadata=dict(value.get("metadata", {})),
            profile_version=str(value["profile_version"]),
        )
        if value.get("stable_hash") != profile.stable_hash:
            raise DeviceProfileError("device profile hash does not match its contents")
        return profile

    @classmethod
    def from_json(cls, payload: str) -> "DeviceCalibrationProfile":
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise DeviceProfileError("device profile JSON must contain an object")
        return cls.from_dict(value)

    @classmethod
    def read_json(cls, path: str | Path) -> "DeviceCalibrationProfile":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def _analytical_record(
    shape: tuple[int, int, int],
    dtype: np.dtype[Any],
    hardware: HardwareProfile,
    timestamp: str,
) -> CalibrationRecord:
    m, k, n = shape
    shapes = ((m, k), (k, n), (m, n))
    traffic = (m * k + k * n + m * n) * dtype.itemsize
    flops = m * k * n
    latency = max(
        flops / hardware.peak_flops_s,
        traffic / hardware.bandwidth_bytes_s,
    ) + hardware.kernel_launch_overhead_s
    return CalibrationRecord(
        operation_family="contraction",
        dtype=dtype.name,
        shapes=shapes,
        strides=tuple(_contiguous_strides(item) for item in shapes),
        measured_latency_seconds=None,
        measured_bandwidth_bytes_per_second=None,
        benchmark_timestamp=timestamp,
        sample_count=0,
        analytical_latency_seconds=latency,
    )


def generate_device_profile(
    *,
    dtype: str = "float32",
    matrix_shapes: tuple[tuple[int, int, int], ...] = (
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
    ),
    warmup: int = 3,
    repeats: int = 10,
    prefer_cuda: bool = True,
    fallback_hardware: HardwareProfile | None = None,
    timestamp: str | None = None,
) -> DeviceCalibrationProfile:
    """Measure CUDA contractions when usable, otherwise emit analytical records."""
    if warmup < 0 or repeats < 1:
        raise DeviceProfileError("warmup must be nonnegative and repeats positive")
    if not matrix_shapes or any(len(shape) != 3 or min(shape) < 1 for shape in matrix_shapes):
        raise DeviceProfileError("matrix calibration shapes must be positive (m, k, n) triples")
    numpy_dtype = np.dtype(dtype)
    generated_at = timestamp or datetime.now(timezone.utc).isoformat()
    fallback = fallback_hardware or HardwareProfile()
    unavailable_reason = "CUDA calibration was not requested"

    torch = None
    if prefer_cuda:
        try:
            import torch as imported_torch

            if imported_torch.cuda.is_available():
                torch = imported_torch
            else:
                unavailable_reason = "torch.cuda.is_available() returned False"
        except (ImportError, OSError, RuntimeError) as error:
            unavailable_reason = f"CUDA probe failed: {type(error).__name__}: {error}"

    if torch is None:
        records = tuple(
            _analytical_record(shape, numpy_dtype, fallback, generated_at)
            for shape in matrix_shapes
        )
        return DeviceCalibrationProfile(
            gpu_name=None,
            compute_capability=None,
            cuda_version=None,
            library_versions={"numpy": np.__version__},
            records=records,
            fallback_hardware=fallback,
            generated_at=generated_at,
            generation_mode="analytical-only",
            metadata={"calibration_unavailable_reason": unavailable_reason},
        )

    torch_dtype = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }.get(numpy_dtype.name)
    if torch_dtype is None:
        raise DeviceProfileError(f"CUDA calibration does not support dtype {numpy_dtype.name!r}")
    properties = torch.cuda.get_device_properties(0)
    device_name = torch.cuda.get_device_name(0)
    records_list: list[CalibrationRecord] = []
    effective_flops: list[float] = []
    effective_bandwidth: list[float] = []
    for m, k, n in matrix_shapes:
        left = torch.randn((m, k), dtype=torch_dtype, device="cuda:0")
        right = torch.randn((k, n), dtype=torch_dtype, device="cuda:0")
        for _ in range(warmup):
            torch.matmul(left, right)
        torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(repeats):
            started = perf_counter()
            output = torch.matmul(left, right)
            torch.cuda.synchronize()
            samples.append(perf_counter() - started)
        latency = float(np.median(np.asarray(samples)))
        shapes = ((m, k), (k, n), (m, n))
        traffic = (m * k + k * n + m * n) * numpy_dtype.itemsize
        bandwidth = traffic / latency
        effective_flops.append((m * k * n) / latency)
        effective_bandwidth.append(bandwidth)
        records_list.append(
            CalibrationRecord(
                operation_family="contraction",
                dtype=numpy_dtype.name,
                shapes=shapes,
                strides=tuple(_contiguous_strides(item) for item in shapes),
                measured_latency_seconds=latency,
                measured_bandwidth_bytes_per_second=bandwidth,
                benchmark_timestamp=generated_at,
                sample_count=repeats,
                analytical_latency_seconds=None,
            )
        )
        del left, right, output
    measured_fallback = HardwareProfile(
        name=f"calibrated-{device_name}",
        memory_bytes=int(properties.total_memory),
        bandwidth_bytes_s=max(effective_bandwidth),
        peak_flops_s=max(effective_flops),
        device="cuda:0",
    )
    capability = torch.cuda.get_device_capability(0)
    cudnn_version = torch.backends.cudnn.version()
    return DeviceCalibrationProfile(
        gpu_name=device_name,
        compute_capability=f"{capability[0]}.{capability[1]}",
        cuda_version=str(torch.version.cuda),
        library_versions={
            "torch": str(torch.__version__),
            "cudnn": "unavailable" if cudnn_version is None else str(cudnn_version),
        },
        records=tuple(records_list),
        fallback_hardware=measured_fallback,
        generated_at=generated_at,
        generation_mode="cuda-calibrated",
        metadata={"synchronization": "torch.cuda.synchronize around every sample"},
    )


__all__ = [
    "CalibrationRecord",
    "DEVICE_PROFILE_SCHEMA",
    "DEVICE_PROFILE_SCHEMA_VERSION",
    "DEVICE_PROFILE_VERSION",
    "DeviceCalibrationProfile",
    "DeviceProfileError",
    "generate_device_profile",
]
