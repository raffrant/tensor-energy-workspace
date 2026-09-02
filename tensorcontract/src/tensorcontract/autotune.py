"""Measured selection for the narrow canonical batched-matmul family."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any, Callable, Mapping

import numpy as np

from .numerics import assess_numerical_output
from .kernels import (
    KernelCandidate,
    KernelCandidateRegistry,
    KernelRequest,
    KernelSelectionError,
)


AUTOTUNE_CACHE_SCHEMA = "tensorcontract.autotune_cache"
AUTOTUNE_CACHE_SCHEMA_VERSION = 1
AUTOTUNE_CACHE_VERSION = "1.0"
CANONICAL_BATCHED_MATMUL_EQUATION = "bik,bkj->bij"


class AutotuneError(ValueError):
    """Raised for invalid workloads, cache data, or tuning runs."""


@dataclass(frozen=True, slots=True)
class DeviceFingerprint:
    """Hardware and software identity that separates measured results."""

    gpu_model: str
    compute_capability: str
    cuda_version: str
    library_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.gpu_model or not self.compute_capability or not self.cuda_version:
            raise AutotuneError("device fingerprint fields cannot be empty")
        if not self.library_versions or any(
            not name or not version for name, version in self.library_versions.items()
        ):
            raise AutotuneError("device fingerprint requires nonempty library versions")


@dataclass(frozen=True, slots=True)
class TuningKey:
    """Complete specialization identity for a measured kernel decision."""

    device: DeviceFingerprint
    shapes: tuple[tuple[int, ...], ...]
    strides: tuple[tuple[int, ...], ...]
    dtype: str
    contraction_equation: str
    workspace_budget_bytes: int | None
    precision_policy: Mapping[str, Any]
    deterministic_required: bool
    candidate_ids: tuple[str, ...]
    tuning_version: str = AUTOTUNE_CACHE_VERSION

    def __post_init__(self) -> None:
        if self.tuning_version != AUTOTUNE_CACHE_VERSION:
            raise AutotuneError(f"unsupported tuning version {self.tuning_version!r}")
        if len(self.shapes) != 2 or len(self.strides) != 2:
            raise AutotuneError("batched matmul requires two shapes and two stride tuples")
        if any(len(shape) != len(stride) for shape, stride in zip(self.shapes, self.strides)):
            raise AutotuneError("each input shape requires one stride per axis")
        if self.workspace_budget_bytes is not None and self.workspace_budget_bytes < 0:
            raise AutotuneError("workspace budget cannot be negative")
        if not self.candidate_ids:
            raise AutotuneError("tuning key requires at least one compatible candidate")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tuning_version": self.tuning_version,
            "device": {
                "gpu_model": self.device.gpu_model,
                "compute_capability": self.device.compute_capability,
                "cuda_version": self.device.cuda_version,
                "library_versions": dict(sorted(self.device.library_versions.items())),
            },
            "shapes": [list(shape) for shape in self.shapes],
            "strides": [list(stride) for stride in self.strides],
            "dtype": self.dtype,
            "contraction_equation": self.contraction_equation,
            "workspace_budget_bytes": self.workspace_budget_bytes,
            "precision_policy": dict(sorted(self.precision_policy.items())),
            "deterministic_required": self.deterministic_required,
            "candidate_ids": list(self.candidate_ids),
        }

    @property
    def digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TuningKey":
        device = value["device"]
        return cls(
            device=DeviceFingerprint(
                gpu_model=str(device["gpu_model"]),
                compute_capability=str(device["compute_capability"]),
                cuda_version=str(device["cuda_version"]),
                library_versions={
                    str(name): str(version)
                    for name, version in device["library_versions"].items()
                },
            ),
            shapes=tuple(tuple(int(item) for item in shape) for shape in value["shapes"]),
            strides=tuple(tuple(int(item) for item in stride) for stride in value["strides"]),
            dtype=str(value["dtype"]),
            contraction_equation=str(value["contraction_equation"]),
            workspace_budget_bytes=value.get("workspace_budget_bytes"),
            precision_policy=dict(value["precision_policy"]),
            deterministic_required=bool(value["deterministic_required"]),
            candidate_ids=tuple(str(item) for item in value["candidate_ids"]),
            tuning_version=str(value["tuning_version"]),
        )


@dataclass(frozen=True, slots=True)
class CandidateMeasurement:
    """Validation and timing outcome for one policy-compatible candidate."""

    candidate_id: str
    median_seconds: float | None
    samples_seconds: tuple[float, ...]
    relative_error: float | None
    validated: bool
    rejection_reason: str | None = None

    def __post_init__(self) -> None:
        if self.validated:
            if self.median_seconds is None or not self.samples_seconds:
                raise AutotuneError("validated measurements require timing samples")
            if self.rejection_reason is not None:
                raise AutotuneError("validated measurements cannot have a rejection reason")
        elif self.median_seconds is not None or self.samples_seconds:
            raise AutotuneError("rejected candidates must not contain timing samples")


@dataclass(frozen=True, slots=True)
class TuningRecord:
    """Persistent result of one complete tuning experiment."""

    key: TuningKey
    selected_candidate_id: str
    measurements: tuple[CandidateMeasurement, ...]
    warmup: int
    repeats: int
    measured_at: str

    def __post_init__(self) -> None:
        validated = {
            item.candidate_id for item in self.measurements if item.validated
        }
        if self.selected_candidate_id not in validated:
            raise AutotuneError("selected candidate must have a validated measurement")
        if self.warmup < 0 or self.repeats < 1:
            raise AutotuneError("cached warmup must be nonnegative and repeats positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.to_dict(),
            "key_digest": self.key.digest,
            "selected_candidate_id": self.selected_candidate_id,
            "measurements": [asdict(item) for item in self.measurements],
            "warmup": self.warmup,
            "repeats": self.repeats,
            "measured_at": self.measured_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TuningRecord":
        key = TuningKey.from_dict(value["key"])
        if value.get("key_digest") != key.digest:
            raise AutotuneError("cached tuning key hash does not match its contents")
        return cls(
            key=key,
            selected_candidate_id=str(value["selected_candidate_id"]),
            measurements=tuple(
                CandidateMeasurement(
                    candidate_id=str(item["candidate_id"]),
                    median_seconds=item.get("median_seconds"),
                    samples_seconds=tuple(float(sample) for sample in item["samples_seconds"]),
                    relative_error=item.get("relative_error"),
                    validated=bool(item["validated"]),
                    rejection_reason=item.get("rejection_reason"),
                )
                for item in value["measurements"]
            ),
            warmup=int(value["warmup"]),
            repeats=int(value["repeats"]),
            measured_at=str(value["measured_at"]),
        )


@dataclass(frozen=True, slots=True)
class CandidateRunner:
    """Callable adapter for one already-allocated kernel implementation."""

    candidate_id: str
    run: Callable[[], Any]
    synchronize: Callable[[], None] = lambda: None
    to_numpy: Callable[[Any], np.ndarray] = np.asarray


@dataclass(frozen=True, slots=True)
class AutotuneReport:
    """Measured selection result, including whether persistence was reused."""

    key_digest: str
    selected_candidate: KernelCandidate
    measurements: tuple[CandidateMeasurement, ...]
    cache_hit: bool
    reason: str


class AutotuneCache:
    """Small versioned JSON cache keyed by complete tuning specialization."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records = self._read()

    def _read(self) -> dict[str, TuningRecord]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise AutotuneError(f"cannot read autotune cache {self.path}: {error}") from error
        if payload.get("schema_name") != AUTOTUNE_CACHE_SCHEMA:
            raise AutotuneError("unsupported autotune cache schema")
        if payload.get("schema_version") != AUTOTUNE_CACHE_SCHEMA_VERSION:
            raise AutotuneError("unsupported autotune cache schema version")
        if payload.get("cache_version") != AUTOTUNE_CACHE_VERSION:
            raise AutotuneError("unsupported autotune cache version")
        records = {
            str(digest): TuningRecord.from_dict(value)
            for digest, value in payload.get("entries", {}).items()
        }
        if any(digest != record.key.digest for digest, record in records.items()):
            raise AutotuneError("autotune cache entry key does not match record")
        return records

    def get(self, key: TuningKey) -> TuningRecord | None:
        return self._records.get(key.digest)

    def put(self, record: TuningRecord) -> None:
        self._records[record.key.digest] = record
        payload = {
            "schema_name": AUTOTUNE_CACHE_SCHEMA,
            "schema_version": AUTOTUNE_CACHE_SCHEMA_VERSION,
            "cache_version": AUTOTUNE_CACHE_VERSION,
            "entries": {
                digest: self._records[digest].to_dict()
                for digest in sorted(self._records)
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)


class MeasurementHarness:
    """Warmup/median harness using explicit synchronization boundaries."""

    def __init__(self, *, warmup: int = 5, repeats: int = 10) -> None:
        if warmup < 0 or repeats < 1:
            raise AutotuneError("warmup must be nonnegative and repeats positive")
        self.warmup = warmup
        self.repeats = repeats

    def measure(self, runner: CandidateRunner) -> tuple[float, tuple[float, ...]]:
        for _ in range(self.warmup):
            runner.run()
        runner.synchronize()
        samples: list[float] = []
        for _ in range(self.repeats):
            runner.synchronize()
            started = perf_counter_ns()
            runner.run()
            runner.synchronize()
            samples.append((perf_counter_ns() - started) / 1_000_000_000.0)
        return median(samples), tuple(samples)


class BatchedMatmulAutotuner:
    """Autotune only ``bik,bkj->bij`` candidates after policy validation."""

    def __init__(
        self,
        registry: KernelCandidateRegistry,
        cache: AutotuneCache,
        *,
        warmup: int = 5,
        repeats: int = 10,
    ) -> None:
        self.registry = registry
        self.cache = cache
        self.harness = MeasurementHarness(warmup=warmup, repeats=repeats)

    def tune(
        self,
        request: KernelRequest,
        *,
        device: DeviceFingerprint,
        equation: str,
        strides: tuple[tuple[int, ...], ...],
        runners: Mapping[str, CandidateRunner],
        reference: np.ndarray,
    ) -> AutotuneReport:
        self._validate_family(request, equation, strides)
        valid = self.registry.valid_candidates(request)
        runnable = tuple(candidate for candidate in valid if candidate.candidate_id in runners)
        if not runnable:
            raise KernelSelectionError("no policy-compatible candidate has a measurement runner")
        key = TuningKey(
            device=device,
            shapes=request.input_shapes,
            strides=strides,
            dtype=request.dtype,
            contraction_equation=equation,
            workspace_budget_bytes=(
                None
                if request.memory_budget_bytes is None
                else request.memory_budget_bytes - request.live_memory_bytes
            ),
            precision_policy=(
                {
                    "policy_type": "numerical",
                    **request.numerical_policy.to_dict(),
                }
                if request.numerical_policy is not None
                else {
                    "policy_type": "legacy_precision",
                    "name": request.precision_policy.name,
                    "allowed_dtypes": list(request.precision_policy.allowed_dtypes),
                    "relative_tolerance": request.precision_policy.relative_tolerance,
                    "absolute_tolerance": request.precision_policy.absolute_tolerance,
                }
            ),
            deterministic_required=request.requires_determinism,
            candidate_ids=tuple(sorted(candidate.candidate_id for candidate in runnable)),
        )
        candidates_by_id = {candidate.candidate_id: candidate for candidate in runnable}
        cached = self.cache.get(key)
        if cached is not None and cached.selected_candidate_id in candidates_by_id:
            selected = candidates_by_id[cached.selected_candidate_id]
            return AutotuneReport(
                key.digest,
                selected,
                cached.measurements,
                True,
                f"reused measured tuning record {key.digest[:12]}; selected "
                f"{selected.candidate_id!r}",
            )

        measurements: list[CandidateMeasurement] = []
        reference_array = np.asarray(reference)
        for candidate in runnable:
            runner = runners[candidate.candidate_id]
            if runner.candidate_id != candidate.candidate_id:
                raise AutotuneError(
                    f"runner key {candidate.candidate_id!r} does not match "
                    f"runner ID {runner.candidate_id!r}"
                )
            try:
                result = np.asarray(runner.to_numpy(runner.run()))
            except Exception as error:
                measurements.append(CandidateMeasurement(
                    candidate.candidate_id,
                    None,
                    (),
                    None,
                    False,
                    f"preflight execution failed: {type(error).__name__}: {error}",
                ))
                continue
            if request.numerical_policy is not None:
                assessment = assess_numerical_output(
                    result, reference_array, request.numerical_policy
                )
                relative_error = assessment.relative_tensor_error
                valid_numerics = assessment.passed
                rejection_detail = "; ".join(assessment.rejection_reasons)
            else:
                relative_error = _relative_error(result, reference_array)
                valid_numerics = result.shape == reference_array.shape and np.allclose(
                    result,
                    reference_array,
                    rtol=request.precision_policy.relative_tolerance,
                    atol=request.precision_policy.absolute_tolerance,
                )
                rejection_detail = "configured rtol/atol were not satisfied"
            if not valid_numerics:
                rejection_reason = (
                    f"numerical policy rejected candidate before timing: "
                    f"{rejection_detail}"
                    if request.numerical_policy is not None
                    else "numerical validation failed before timing"
                )
                measurements.append(CandidateMeasurement(
                    candidate.candidate_id,
                    None,
                    (),
                    relative_error,
                    False,
                    rejection_reason,
                ))
                continue
            try:
                measured_median, samples = self.harness.measure(runner)
            except Exception as error:
                measurements.append(CandidateMeasurement(
                    candidate.candidate_id,
                    None,
                    (),
                    relative_error,
                    False,
                    f"measurement failed: {type(error).__name__}: {error}",
                ))
                continue
            measurements.append(CandidateMeasurement(
                candidate.candidate_id,
                measured_median,
                samples,
                relative_error,
                True,
            ))

        measured = [item for item in measurements if item.validated]
        if not measured:
            raise AutotuneError("all policy-compatible candidates failed numerical validation")
        selected_measurement = min(
            measured,
            key=lambda item: (item.median_seconds, item.candidate_id),
        )
        selected = candidates_by_id[selected_measurement.candidate_id]
        record = TuningRecord(
            key,
            selected.candidate_id,
            tuple(measurements),
            self.harness.warmup,
            self.harness.repeats,
            datetime.now(timezone.utc).isoformat(),
        )
        self.cache.put(record)
        timing_text = ", ".join(
            f"{item.candidate_id}={item.median_seconds:.9g}s"
            for item in measured
            if item.median_seconds is not None
        )
        return AutotuneReport(
            key.digest,
            selected,
            tuple(measurements),
            False,
            f"selected {selected.candidate_id!r} by measured median latency "
            f"({timing_text}); all timed candidates passed policy and numerical validation",
        )

    @staticmethod
    def _validate_family(
        request: KernelRequest,
        equation: str,
        strides: tuple[tuple[int, ...], ...],
    ) -> None:
        if request.operation != "contraction" or equation != CANONICAL_BATCHED_MATMUL_EQUATION:
            raise AutotuneError(
                "Stage 11 tunes only canonical batched matmul 'bik,bkj->bij'"
            )
        if len(request.input_shapes) != 2 or any(
            len(shape) != 3 for shape in request.input_shapes
        ):
            raise AutotuneError("canonical batched matmul requires two rank-3 inputs")
        left, right = request.input_shapes
        if left[0] != right[0] or left[2] != right[1] or request.output_shape != (
            left[0], left[1], right[2]
        ):
            raise AutotuneError("input and output shapes are not canonical batched matmul")
        if len(strides) != 2 or any(len(stride) != 3 for stride in strides):
            raise AutotuneError("canonical batched matmul requires two rank-3 stride tuples")


def _relative_error(actual: np.ndarray, reference: np.ndarray) -> float | None:
    if actual.shape != reference.shape:
        return None
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(reference)):
        return None
    numerator = float(np.max(np.abs(actual - reference), initial=0.0))
    denominator = float(np.max(np.abs(reference), initial=0.0))
    return numerator if denominator == 0.0 else numerator / denominator


def detect_torch_cuda_fingerprint(device_index: int = 0) -> DeviceFingerprint:
    """Lazily capture the CUDA identity used by the tuning key."""
    try:
        import torch
    except (ImportError, OSError) as error:
        raise AutotuneError("PyTorch is unavailable") from error
    if not torch.cuda.is_available():
        raise AutotuneError("PyTorch CUDA is unavailable")
    properties = torch.cuda.get_device_properties(device_index)
    libraries = {"torch": str(torch.__version__)}
    try:
        import triton
    except (ImportError, OSError):
        pass
    else:
        libraries["triton"] = str(triton.__version__)
    return DeviceFingerprint(
        gpu_model=str(properties.name),
        compute_capability=f"{properties.major}.{properties.minor}",
        cuda_version=str(torch.version.cuda),
        library_versions=libraries,
    )


def create_cuda_batched_matmul_registry() -> KernelCandidateRegistry:
    """Describe installed CUDA batched-matmul implementations.

    Runtime CUDA usability is still established by runner construction and by
    the request's explicit ``available_backends`` field.
    """
    try:
        from .backends.torch import TorchBackend as _TorchBackend  # noqa: F401
    except (ImportError, OSError) as error:
        raise AutotuneError("the optional PyTorch backend is not installed") from error
    registry = KernelCandidateRegistry()
    implementations = [("torch", "torch.matmul")]
    try:
        from .backends.triton import TritonBackend as _TritonBackend  # noqa: F401
    except (ImportError, OSError):
        pass
    else:
        implementations.append(("triton", "TritonBackend._launch_batched_matmul"))
    for dtype in ("float16", "float32"):
        for backend, implementation in implementations:
            registry.register(KernelCandidate(
                candidate_id=f"{backend}-batched-matmul-{dtype}",
                operation="contraction",
                backend=backend,
                dtype=dtype,
                layouts=("contiguous",),
                workspace_bytes=0,
                deterministic=False,
                device_types=("cuda",),
                metadata={
                    "implementation": implementation,
                    "family": CANONICAL_BATCHED_MATMUL_EQUATION,
                    "availability": "optional",
                    "accumulation_dtype": (
                        "float32" if dtype in ("float16", "float32") else dtype
                    ),
                    "may_use_tf32": backend == "torch",
                },
            ))
    return registry


def make_cuda_batched_matmul_runners(left: Any, right: Any) -> dict[str, CandidateRunner]:
    """Create runners for valid contiguous CUDA PyTorch inputs.

    Triton is included only when it is installed. Numerical validation and all
    policy checks still run before either implementation is timed.
    """
    try:
        import torch
    except (ImportError, OSError) as error:
        raise AutotuneError("PyTorch is unavailable") from error
    if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
        raise AutotuneError("CUDA batched-matmul runners require PyTorch tensors")
    if left.device.type != "cuda" or right.device != left.device:
        raise AutotuneError("inputs must be on the same CUDA device")
    if left.dtype != right.dtype or left.dtype not in (torch.float16, torch.float32):
        raise AutotuneError("inputs must share dtype float16 or float32")
    if (
        left.ndim != 3
        or right.ndim != 3
        or left.shape[0] != right.shape[0]
        or left.shape[2] != right.shape[1]
    ):
        raise AutotuneError("inputs are not compatible rank-3 batched matrices")
    if not left.is_contiguous() or not right.is_contiguous():
        raise AutotuneError("Stage 11 runners require contiguous inputs")
    if left.requires_grad or right.requires_grad:
        raise AutotuneError("Stage 11 runners do not tune autograd inputs")
    dtype = str(left.dtype).removeprefix("torch.")
    synchronize = lambda: torch.cuda.synchronize(left.device)
    to_numpy = lambda value: value.detach().cpu().numpy()
    runners = {
        f"torch-batched-matmul-{dtype}": CandidateRunner(
            f"torch-batched-matmul-{dtype}",
            lambda: torch.matmul(left, right),
            synchronize,
            to_numpy,
        )
    }
    try:
        from .backends.triton import TritonBackend
    except (ImportError, OSError):
        pass
    else:
        runners[f"triton-batched-matmul-{dtype}"] = CandidateRunner(
            f"triton-batched-matmul-{dtype}",
            lambda: TritonBackend._launch_batched_matmul(left, right),
            synchronize,
            to_numpy,
        )
    return runners


__all__ = [
    "AUTOTUNE_CACHE_SCHEMA",
    "AUTOTUNE_CACHE_SCHEMA_VERSION",
    "AUTOTUNE_CACHE_VERSION",
    "AutotuneCache",
    "AutotuneError",
    "AutotuneReport",
    "BatchedMatmulAutotuner",
    "CANONICAL_BATCHED_MATMUL_EQUATION",
    "CandidateMeasurement",
    "CandidateRunner",
    "create_cuda_batched_matmul_registry",
    "DeviceFingerprint",
    "MeasurementHarness",
    "make_cuda_batched_matmul_runners",
    "TuningKey",
    "TuningRecord",
    "detect_torch_cuda_fingerprint",
]
