"""Scientific numerical policies and backend-neutral output validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


_DTYPE_PROPERTIES = {
    "float16": ("real", 16, 2),
    "bfloat16": ("real", 16, 2),
    "float32": ("real", 32, 4),
    "float64": ("real", 64, 8),
    "complex64": ("complex", 32, 8),
    "complex128": ("complex", 64, 16),
}


def normalize_dtype(dtype: str) -> str:
    """Normalize NumPy/PyTorch-style dtype names without importing PyTorch."""
    value = str(dtype).removeprefix("torch.").removeprefix("numpy.")
    if value not in _DTYPE_PROPERTIES:
        raise ValueError(f"unsupported numerical-policy dtype {dtype!r}")
    return value


@dataclass(frozen=True, slots=True)
class NumericalPolicy:
    """Storage, accumulation, error, and reproducibility requirements.

    Reduced storage is never inferred. Selecting ``float16`` or ``bfloat16``
    therefore requires the caller to name it explicitly and still pass the
    configured validation bounds. TF32 is forbidden unless explicitly allowed.
    """

    storage_dtype: str = "complex64"
    accumulation_dtype: str = "complex128"
    maximum_relative_error: float = 1e-6
    deterministic: bool = True
    maximum_absolute_error: float | None = None
    maximum_norm_drift: float | None = None
    maximum_observable_error: float | None = None
    maximum_fidelity_error: float | None = None
    allow_tf32: bool = False

    def __post_init__(self) -> None:
        storage = normalize_dtype(self.storage_dtype)
        accumulation = normalize_dtype(self.accumulation_dtype)
        object.__setattr__(self, "storage_dtype", storage)
        object.__setattr__(self, "accumulation_dtype", accumulation)
        storage_kind, storage_bits, _ = _DTYPE_PROPERTIES[storage]
        accumulation_kind, accumulation_bits, _ = _DTYPE_PROPERTIES[accumulation]
        if storage_kind == "complex" and accumulation_kind != "complex":
            raise ValueError("complex storage requires complex accumulation")
        if accumulation_bits < storage_bits:
            raise ValueError("accumulation precision cannot be lower than storage precision")
        for name in (
            "maximum_relative_error",
            "maximum_absolute_error",
            "maximum_norm_drift",
            "maximum_observable_error",
            "maximum_fidelity_error",
        ):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def storage_bytes(self) -> int:
        return _DTYPE_PROPERTIES[self.storage_dtype][2]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "NumericalPolicy":
        return cls(
            storage_dtype=str(value["storage_dtype"]),
            accumulation_dtype=str(value["accumulation_dtype"]),
            maximum_relative_error=float(value["maximum_relative_error"]),
            deterministic=bool(value["deterministic"]),
            maximum_absolute_error=_optional_float(value.get("maximum_absolute_error")),
            maximum_norm_drift=_optional_float(value.get("maximum_norm_drift")),
            maximum_observable_error=_optional_float(
                value.get("maximum_observable_error")
            ),
            maximum_fidelity_error=_optional_float(value.get("maximum_fidelity_error")),
            allow_tf32=bool(value.get("allow_tf32", False)),
        )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True, slots=True)
class NumericalAssessment:
    """Measured numerical metrics and explicit policy decision."""

    passed: bool
    relative_tensor_error: float | None
    maximum_absolute_error: float | None
    norm_drift: float | None
    observable_error: float | None
    fidelity_error: float | None
    reproducibility_error: float | None
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["rejection_reasons"] = list(self.rejection_reasons)
        return value


def _relative_l2_error(actual: np.ndarray, reference: np.ndarray) -> float:
    difference = float(np.linalg.norm((actual - reference).reshape(-1)))
    scale = float(np.linalg.norm(reference.reshape(-1)))
    return difference if scale == 0.0 else difference / scale


def _fidelity_error(actual: np.ndarray, reference: np.ndarray) -> float | None:
    actual_flat = actual.reshape(-1)
    reference_flat = reference.reshape(-1)
    actual_norm = float(np.linalg.norm(actual_flat))
    reference_norm = float(np.linalg.norm(reference_flat))
    if actual_norm == 0.0 or reference_norm == 0.0:
        return None
    overlap = abs(np.vdot(reference_flat, actual_flat)) / (reference_norm * actual_norm)
    fidelity = min(1.0, max(0.0, float(overlap) ** 2))
    return 1.0 - fidelity


def assess_numerical_output(
    actual: Any,
    reference: Any,
    policy: NumericalPolicy,
    *,
    observable_actual: float | complex | None = None,
    observable_reference: float | complex | None = None,
    alternate_outputs: Sequence[Any] = (),
) -> NumericalAssessment:
    """Validate tensor error plus optional workload-relevant metrics."""
    actual_array = np.asarray(actual)
    reference_array = np.asarray(reference)
    reasons: list[str] = []
    if actual_array.shape != reference_array.shape:
        return NumericalAssessment(
            False, None, None, None, None, None, None,
            (f"shape {actual_array.shape} does not match reference {reference_array.shape}",),
        )
    if not np.all(np.isfinite(actual_array)) or not np.all(np.isfinite(reference_array)):
        return NumericalAssessment(
            False, None, None, None, None, None, None,
            ("candidate or reference contains a non-finite value",),
        )

    relative_error = _relative_l2_error(actual_array, reference_array)
    absolute_error = float(np.max(np.abs(actual_array - reference_array), initial=0.0))
    reference_norm = float(np.linalg.norm(reference_array.reshape(-1)))
    norm_drift = abs(float(np.linalg.norm(actual_array.reshape(-1))) - reference_norm)
    norm_drift = norm_drift if reference_norm == 0.0 else norm_drift / reference_norm
    if relative_error > policy.maximum_relative_error:
        reasons.append(
            f"relative tensor error {relative_error:.6g} exceeds "
            f"{policy.maximum_relative_error:.6g}"
        )
    if (
        policy.maximum_absolute_error is not None
        and absolute_error > policy.maximum_absolute_error
    ):
        reasons.append(
            f"maximum absolute error {absolute_error:.6g} exceeds "
            f"{policy.maximum_absolute_error:.6g}"
        )
    if policy.maximum_norm_drift is not None and norm_drift > policy.maximum_norm_drift:
        reasons.append(
            f"norm drift {norm_drift:.6g} exceeds {policy.maximum_norm_drift:.6g}"
        )

    observable_error = None
    if policy.maximum_observable_error is not None:
        if observable_actual is None or observable_reference is None:
            reasons.append("observable validation was required but values were not supplied")
        else:
            observable_error = float(abs(observable_actual - observable_reference))
            if observable_error > policy.maximum_observable_error:
                reasons.append(
                    f"observable error {observable_error:.6g} exceeds "
                    f"{policy.maximum_observable_error:.6g}"
                )

    fidelity_error = None
    if policy.maximum_fidelity_error is not None:
        fidelity_error = _fidelity_error(actual_array, reference_array)
        if fidelity_error is None:
            reasons.append("fidelity is undefined for a zero-norm state")
        elif fidelity_error > policy.maximum_fidelity_error:
            reasons.append(
                f"fidelity error {fidelity_error:.6g} exceeds "
                f"{policy.maximum_fidelity_error:.6g}"
            )

    reproducibility_error = None
    if alternate_outputs:
        errors = []
        for output in alternate_outputs:
            candidate = np.asarray(output)
            if candidate.shape != actual_array.shape:
                reasons.append("alternate execution order produced a different shape")
                continue
            errors.append(float(np.max(np.abs(candidate - actual_array), initial=0.0)))
        reproducibility_error = max(errors, default=0.0)
        if policy.deterministic and reproducibility_error != 0.0:
            reasons.append(
                f"deterministic policy requires identical executions; maximum difference "
                f"is {reproducibility_error:.6g}"
            )

    return NumericalAssessment(
        not reasons,
        relative_error,
        absolute_error,
        norm_drift,
        observable_error,
        fidelity_error,
        reproducibility_error,
        tuple(reasons),
    )


__all__ = [
    "NumericalAssessment",
    "NumericalPolicy",
    "assess_numerical_output",
    "normalize_dtype",
]
