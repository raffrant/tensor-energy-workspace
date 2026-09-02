"""Versioned energy calibration for real, runnable kernel candidates."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np


ENERGY_PROFILE_SCHEMA = "tensorcontract.candidate_energy_profile"
ENERGY_PROFILE_SCHEMA_VERSION = 1
ENERGY_PROFILE_VERSION = "1.0"
COEFFICIENT_PROFILE_SCHEMA = "tensorcontract.energy_profile"
COEFFICIENT_PROFILE_SCHEMA_VERSION = 1


class EnergyCalibrationError(ValueError):
    pass


@dataclass(frozen=True)
class EnergyProfile:
    """Backend/dtype-specific linear energy model, expressed in joules."""

    device_name: str
    device_uuid: str | None
    backend: str
    dtype: str
    measurement_method: str
    joules_per_flop: float
    joules_per_byte_moved: float
    joules_per_launch: float
    calibration_timestamp: str
    workload: str
    provenance: Mapping[str, Any] | None = None
    quality: Mapping[str, float | int | str | None] | None = None
    profile_version: str = ENERGY_PROFILE_VERSION

    def __post_init__(self) -> None:
        required = (
            self.device_name, self.backend, self.dtype,
            self.measurement_method, self.calibration_timestamp, self.workload,
        )
        if any(not value for value in required):
            raise EnergyCalibrationError("energy profile identity fields cannot be empty")
        if self.device_uuid is not None and not self.device_uuid:
            raise EnergyCalibrationError("device UUID must be nonempty when supplied")
        if self.profile_version != ENERGY_PROFILE_VERSION:
            raise EnergyCalibrationError(f"unsupported energy profile version {self.profile_version!r}")
        coefficients = (
            self.joules_per_flop, self.joules_per_byte_moved,
            self.joules_per_launch,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in coefficients):
            raise EnergyCalibrationError("energy coefficients must be finite and nonnegative")
        if not any(value > 0.0 for value in coefficients):
            raise EnergyCalibrationError("at least one energy coefficient must be positive")
        if self.provenance is not None and not isinstance(self.provenance, Mapping):
            raise EnergyCalibrationError("energy profile provenance must be a mapping")
        if self.quality is not None:
            if not isinstance(self.quality, Mapping):
                raise EnergyCalibrationError("energy profile quality must be a mapping")
            for name, value in self.quality.items():
                if not name:
                    raise EnergyCalibrationError("energy profile quality keys cannot be empty")
                if isinstance(value, float) and not math.isfinite(value):
                    raise EnergyCalibrationError("energy profile quality values must be finite")

    def estimate(self, *, flops: int, bytes_moved: int, launches: int) -> float:
        if min(flops, bytes_moved, launches) < 0:
            raise EnergyCalibrationError("energy estimate inputs must be nonnegative")
        return (
            self.joules_per_flop * flops
            + self.joules_per_byte_moved * bytes_moved
            + self.joules_per_launch * launches
        )

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_name": COEFFICIENT_PROFILE_SCHEMA,
            "schema_version": COEFFICIENT_PROFILE_SCHEMA_VERSION,
            "profile_version": self.profile_version,
            "device_name": self.device_name,
            "device_uuid": self.device_uuid,
            "backend": self.backend,
            "dtype": self.dtype,
            "measurement_method": self.measurement_method,
            "coefficients": {
                "joules_per_flop": self.joules_per_flop,
                "joules_per_byte_moved": self.joules_per_byte_moved,
                "joules_per_launch": self.joules_per_launch,
            },
            "calibration_timestamp": self.calibration_timestamp,
            "workload": self.workload,
            "provenance": None if self.provenance is None else dict(self.provenance),
            "quality": None if self.quality is None else dict(self.quality),
        }

    @property
    def stable_hash(self) -> str:
        canonical = json.dumps(self._payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(canonical.encode()).hexdigest()

    @property
    def profile_id(self) -> str:
        return self.stable_hash[:16]

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "stable_hash": self.stable_hash}

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n")
        return target

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any], *, backend: str | None = None,
        dtype: str | None = None,
    ) -> "EnergyProfile":
        if value.get("schema_name") != COEFFICIENT_PROFILE_SCHEMA:
            raise EnergyCalibrationError(f"unsupported energy profile schema {value.get('schema_name')!r}")
        if value.get("schema_version") != COEFFICIENT_PROFILE_SCHEMA_VERSION:
            raise EnergyCalibrationError(f"unsupported energy profile schema version {value.get('schema_version')!r}")
        try:
            coefficients = value["coefficients"]
            profile = cls(
                device_name=str(value["device_name"]),
                device_uuid=None if value.get("device_uuid") is None else str(value["device_uuid"]),
                backend=str(value["backend"]), dtype=str(value["dtype"]),
                measurement_method=str(value["measurement_method"]),
                joules_per_flop=float(coefficients["joules_per_flop"]),
                joules_per_byte_moved=float(coefficients["joules_per_byte_moved"]),
                joules_per_launch=float(coefficients["joules_per_launch"]),
                calibration_timestamp=str(value["calibration_timestamp"]),
                workload=str(value["workload"]), provenance=value.get("provenance"),
                quality=value.get("quality"), profile_version=str(value["profile_version"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise EnergyCalibrationError(f"malformed energy profile: {error}") from error
        if value.get("stable_hash") != profile.stable_hash:
            raise EnergyCalibrationError("energy profile hash does not match its contents")
        if backend is not None and profile.backend != backend:
            raise EnergyCalibrationError(
                f"energy profile backend {profile.backend!r} is incompatible with {backend!r}"
            )
        if dtype is not None and profile.dtype != dtype:
            raise EnergyCalibrationError(
                f"energy profile dtype {profile.dtype!r} is incompatible with {dtype!r}"
            )
        return profile

    @classmethod
    def read_json(
        cls, path: str | Path, *, backend: str | None = None,
        dtype: str | None = None,
    ) -> "EnergyProfile":
        try:
            value = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise EnergyCalibrationError(f"cannot load energy profile: {error}") from error
        if not isinstance(value, dict):
            raise EnergyCalibrationError("energy profile JSON must contain an object")
        return cls.from_dict(value, backend=backend, dtype=dtype)


@dataclass(frozen=True, slots=True)
class CandidateEnergyRecord:
    candidate_id: str
    dtype: str
    shapes: tuple[tuple[int, ...], ...]
    iterations: int
    energy_j: float | None
    energy_per_execution_j: float | None
    duration_s: float
    measurement_method: str
    measurement_valid: bool
    power_sample_count: int
    fallback_reason: str | None
    numerically_valid: bool
    maximum_absolute_error: float | None

    def __post_init__(self) -> None:
        if self.iterations < 1 or self.duration_s < 0 or self.power_sample_count < 0:
            raise EnergyCalibrationError("invalid candidate measurement dimensions")
        if self.measurement_valid != (self.energy_j is not None and self.energy_j > 0):
            raise EnergyCalibrationError("valid energy must be present and positive")
        if self.measurement_valid and self.energy_per_execution_j != self.energy_j / self.iterations:
            raise EnergyCalibrationError("per-execution energy is inconsistent")
        if not self.measurement_valid and self.energy_per_execution_j is not None:
            raise EnergyCalibrationError("invalid measurements cannot report per-execution energy")


@dataclass(frozen=True)
class CandidateEnergyProfile:
    device: Mapping[str, Any]
    generated_at: str
    records: tuple[CandidateEnergyRecord, ...]
    metadata: Mapping[str, Any]
    profile_version: str = ENERGY_PROFILE_VERSION

    def __post_init__(self) -> None:
        if self.profile_version != ENERGY_PROFILE_VERSION or not self.generated_at:
            raise EnergyCalibrationError("unsupported or incomplete energy profile")
        if not self.records:
            raise EnergyCalibrationError("energy profile requires candidate records")

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_name": ENERGY_PROFILE_SCHEMA,
            "schema_version": ENERGY_PROFILE_SCHEMA_VERSION,
            "profile_version": self.profile_version,
            "device": dict(self.device),
            "generated_at": self.generated_at,
            "records": [asdict(record) for record in self.records],
            "metadata": dict(self.metadata),
        }

    @property
    def stable_hash(self) -> str:
        canonical = json.dumps(self._payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(canonical.encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "stable_hash": self.stable_hash}

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return target

    def find_record(
        self, *, candidate_id: str, dtype: str,
        shapes: tuple[tuple[int, ...], ...],
    ) -> CandidateEnergyRecord | None:
        """Return an exact valid match; calibration is never interpolated."""
        for record in self.records:
            if (
                record.candidate_id == candidate_id
                and record.dtype == dtype
                and record.shapes == shapes
                and record.measurement_valid
                and record.numerically_valid
                and record.energy_per_execution_j is not None
            ):
                return record
        return None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CandidateEnergyProfile":
        if value.get("schema_name") != ENERGY_PROFILE_SCHEMA:
            raise EnergyCalibrationError("unsupported candidate energy profile schema")
        if value.get("schema_version") != ENERGY_PROFILE_SCHEMA_VERSION:
            raise EnergyCalibrationError("unsupported candidate energy profile schema version")
        profile = cls(
            device=dict(value["device"]), generated_at=str(value["generated_at"]),
            records=tuple(CandidateEnergyRecord(
                candidate_id=str(item["candidate_id"]), dtype=str(item["dtype"]),
                shapes=tuple(tuple(int(axis) for axis in shape) for shape in item["shapes"]),
                iterations=int(item["iterations"]), energy_j=item.get("energy_j"),
                energy_per_execution_j=item.get("energy_per_execution_j"),
                duration_s=float(item["duration_s"]),
                measurement_method=str(item["measurement_method"]),
                measurement_valid=bool(item["measurement_valid"]),
                power_sample_count=int(item["power_sample_count"]),
                fallback_reason=item.get("fallback_reason"),
                numerically_valid=bool(item["numerically_valid"]),
                maximum_absolute_error=item.get("maximum_absolute_error"),
            ) for item in value["records"]),
            metadata=dict(value.get("metadata", {})),
            profile_version=str(value["profile_version"]),
        )
        if value.get("stable_hash") != profile.stable_hash:
            raise EnergyCalibrationError("candidate energy profile hash does not match")
        return profile

    @classmethod
    def read_json(cls, path: str | Path) -> "CandidateEnergyProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def benchmark_candidate(
    *, candidate_id: str, dtype: str, shapes: tuple[tuple[int, ...], ...],
    iterations: int, run: Callable[[], Any], synchronize: Callable[[], None],
    to_numpy: Callable[[Any], np.ndarray], reference: np.ndarray,
    measure: Callable[[Callable[[], Any], Callable[[], None]], Any],
    rtol: float, atol: float,
) -> CandidateEnergyRecord:
    """Measure steady-state iterations and validate the measured output afterward."""
    last: Any = None

    def execute() -> Any:
        nonlocal last
        for _ in range(iterations):
            last = run()
        return last

    measured = measure(execute, synchronize)
    actual = np.asarray(to_numpy(measured.value))
    numerically_valid = actual.shape == reference.shape and bool(
        np.allclose(actual, reference, rtol=rtol, atol=atol)
    )
    maximum_error = (
        float(np.max(np.abs(actual - reference), initial=0.0))
        if actual.shape == reference.shape else None
    )
    energy = measured.measurement.energy_j
    valid = bool(measured.measurement.valid and numerically_valid and energy is not None and energy > 0)
    reason = measured.measurement.fallback_reason
    if not numerically_valid:
        reason = "post-measurement numerical validation failed"
    return CandidateEnergyRecord(
        candidate_id, dtype, shapes, iterations, energy if valid else None,
        energy / iterations if valid and energy is not None else None,
        measured.measurement.duration_s, measured.measurement.method,
        valid, measured.measurement.sample_count, reason,
        numerically_valid, maximum_error,
    )


__all__ = [
    "CandidateEnergyProfile", "CandidateEnergyRecord", "EnergyCalibrationError", "EnergyProfile",
    "COEFFICIENT_PROFILE_SCHEMA", "COEFFICIENT_PROFILE_SCHEMA_VERSION",
    "ENERGY_PROFILE_SCHEMA", "ENERGY_PROFILE_SCHEMA_VERSION", "ENERGY_PROFILE_VERSION",
    "benchmark_candidate",
]
