"""Deterministic, trace-guided replanning for repeated symbolic workloads.

This module is deliberately a controller around the two existing symbolic
planning strategies.  It does not add a new contraction planner or a learned
cost model.  A candidate is measured only after cached or analytical evidence
predicts an improvement, and it is retained only after numerical validation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from typing import Any, Mapping

import numpy as np

from .backends import ExecutionTrace, execute_with_trace
from .numerics import assess_numerical_output
from .symbolics import (
    SymbolicExecutionPlan,
    SymbolicGraph,
    SymbolicPlannerOptions,
    plan_symbolic_contractions,
)


PROFILE_GUIDED_CACHE_SCHEMA = "tensorcontract.profile_guided_cache"
PROFILE_GUIDED_CACHE_SCHEMA_VERSION = 1
PROFILE_GUIDED_CACHE_VERSION = "1.0"
PROFILE_GUIDED_REPORT_SCHEMA = "tensorcontract.profile_guided_report"
PROFILE_GUIDED_REPORT_SCHEMA_VERSION = 1


class ProfileGuidedError(ValueError):
    """Raised when feedback data or constraints are invalid."""


@dataclass(frozen=True, slots=True)
class ProfileGuidedPolicy:
    """Conservative thresholds and repeat counts for the feedback loop."""

    warmup: int = 1
    repeats: int = 5
    minimum_expected_relative_improvement: float = 0.05
    minimum_measured_relative_improvement: float = 0.02
    memory_budget_bytes: int | None = None
    absolute_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        if self.warmup < 0 or self.repeats < 1:
            raise ProfileGuidedError("warmup must be nonnegative and repeats positive")
        for name in (
            "minimum_expected_relative_improvement",
            "minimum_measured_relative_improvement",
            "absolute_tolerance",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0.0:
                raise ProfileGuidedError(f"{name} must be finite and nonnegative")
        if self.memory_budget_bytes is not None and self.memory_budget_bytes < 1:
            raise ProfileGuidedError("memory_budget_bytes must be positive")


@dataclass(frozen=True, slots=True)
class PlanObservation:
    """Validated measured evidence for one concrete plan signature."""

    workload_key: str
    strategy: str
    plan_signature: str
    backend: str
    median_seconds: float
    samples_seconds: tuple[float, ...]
    relative_error: float | None
    measured_at: str
    peak_memory_bytes: int

    def __post_init__(self) -> None:
        if not self.workload_key or not self.strategy or not self.plan_signature:
            raise ProfileGuidedError("plan observations require stable identities")
        if not self.backend or not self.samples_seconds:
            raise ProfileGuidedError("plan observations require backend timing samples")
        if self.median_seconds <= 0.0 or any(value <= 0.0 for value in self.samples_seconds):
            raise ProfileGuidedError("plan observation timings must be positive")
        if self.relative_error is not None and self.relative_error < 0.0:
            raise ProfileGuidedError("relative error cannot be negative")
        if self.peak_memory_bytes < 0:
            raise ProfileGuidedError("peak memory cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["samples_seconds"] = list(self.samples_seconds)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PlanObservation":
        return cls(
            workload_key=str(value["workload_key"]),
            strategy=str(value["strategy"]),
            plan_signature=str(value["plan_signature"]),
            backend=str(value["backend"]),
            median_seconds=float(value["median_seconds"]),
            samples_seconds=tuple(float(item) for item in value["samples_seconds"]),
            relative_error=(
                None if value.get("relative_error") is None
                else float(value["relative_error"])
            ),
            measured_at=str(value["measured_at"]),
            peak_memory_bytes=int(value["peak_memory_bytes"]),
        )


class ProfileGuidedCache:
    """Versioned JSON cache of validated whole-plan measurements."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = None if path is None else Path(path)
        self._observations = self._read()

    @staticmethod
    def _key(workload_key: str, plan_signature: str, backend: str) -> str:
        payload = f"{workload_key}\0{plan_signature}\0{backend}"
        return sha256(payload.encode("utf-8")).hexdigest()

    def _read(self) -> dict[str, PlanObservation]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProfileGuidedError(
                f"cannot read profile-guided cache {self.path}: {error}"
            ) from error
        if payload.get("schema_name") != PROFILE_GUIDED_CACHE_SCHEMA:
            raise ProfileGuidedError("unsupported profile-guided cache schema")
        if payload.get("schema_version") != PROFILE_GUIDED_CACHE_SCHEMA_VERSION:
            raise ProfileGuidedError("unsupported profile-guided cache schema version")
        if payload.get("cache_version") != PROFILE_GUIDED_CACHE_VERSION:
            raise ProfileGuidedError("unsupported profile-guided cache version")
        observations = {
            str(key): PlanObservation.from_dict(value)
            for key, value in payload.get("observations", {}).items()
        }
        for key, observation in observations.items():
            if key != self._key(
                observation.workload_key,
                observation.plan_signature,
                observation.backend,
            ):
                raise ProfileGuidedError("profile-guided cache key is inconsistent")
        return observations

    def get(
        self, workload_key: str, plan_signature: str, backend: str
    ) -> PlanObservation | None:
        return self._observations.get(self._key(workload_key, plan_signature, backend))

    def put(self, observation: PlanObservation) -> None:
        key = self._key(
            observation.workload_key,
            observation.plan_signature,
            observation.backend,
        )
        self._observations[key] = observation
        if self.path is None:
            return
        payload = {
            "schema_name": PROFILE_GUIDED_CACHE_SCHEMA,
            "schema_version": PROFILE_GUIDED_CACHE_SCHEMA_VERSION,
            "cache_version": PROFILE_GUIDED_CACHE_VERSION,
            "observations": {
                item: self._observations[item].to_dict()
                for item in sorted(self._observations)
            },
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)

    @property
    def observation_count(self) -> int:
        return len(self._observations)


@dataclass(frozen=True, slots=True)
class PredictionError:
    """Largest per-operation prediction error or measured bottleneck."""

    operation: str
    classification: str
    measured_seconds: float
    predicted_seconds: float | None
    absolute_error_seconds: float | None
    relative_error: float | None
    explanation: str


@dataclass(frozen=True, slots=True)
class MeasuredPlan:
    """A plan, representative trace, and synchronized measurement samples."""

    plan: SymbolicExecutionPlan
    observation: PlanObservation
    trace: ExecutionTrace
    value: Any = field(compare=False, repr=False)


@dataclass(frozen=True)
class ProfileGuidedResult:
    """Complete, inspectable decision from one feedback iteration."""

    selected_plan: SymbolicExecutionPlan
    initial: MeasuredPlan
    candidate: MeasuredPlan | None
    bottleneck: PredictionError
    workload_key: str
    replanning_attempted: bool
    selected_strategy: str
    expected_improvement_source: str | None
    expected_relative_improvement: float | None
    measured_relative_improvement: float | None
    reason: str
    constraints: dict[str, Any]

    @property
    def selected_measurement(self) -> MeasuredPlan:
        """Return the validated measurement associated with the retained plan."""
        if (
            self.candidate is not None
            and plan_signature(self.candidate.plan) == plan_signature(self.selected_plan)
        ):
            return self.candidate
        return self.initial

    @property
    def value(self) -> Any:
        """Return the already-computed numerical value of the retained plan."""
        return self.selected_measurement.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_name": PROFILE_GUIDED_REPORT_SCHEMA,
            "schema_version": PROFILE_GUIDED_REPORT_SCHEMA_VERSION,
            "workload_key": self.workload_key,
            "replanning_attempted": self.replanning_attempted,
            "selected_strategy": self.selected_strategy,
            "expected_improvement_source": self.expected_improvement_source,
            "expected_relative_improvement": self.expected_relative_improvement,
            "measured_relative_improvement": self.measured_relative_improvement,
            "reason": self.reason,
            "constraints": self.constraints,
            "bottleneck": asdict(self.bottleneck),
            "initial": _measured_summary(self.initial),
            "candidate": (
                None if self.candidate is None else _measured_summary(self.candidate)
            ),
            "selected_plan_signature": plan_signature(self.selected_plan),
            "selected_median_seconds": (
                self.selected_measurement.observation.median_seconds
            ),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def write_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return output


def _measured_summary(measured: MeasuredPlan) -> dict[str, Any]:
    return {
        "strategy": measured.plan.strategy,
        "plan_signature": measured.observation.plan_signature,
        "median_seconds": measured.observation.median_seconds,
        "samples_seconds": list(measured.observation.samples_seconds),
        "relative_error": measured.observation.relative_error,
        "peak_memory_bytes": measured.observation.peak_memory_bytes,
        "estimated_runtime_seconds": measured.plan.cost.estimated_runtime_seconds,
        "runtime_prediction_source": measured.plan.cost.runtime_prediction_source,
        "trace": measured.trace.to_dict(),
    }


def plan_signature(plan: SymbolicExecutionPlan) -> str:
    """Hash only execution-relevant order and tensor signatures."""
    payload = {
        "precision_bytes": plan.precision_bytes,
        "steps": [
            {
                "operation_type": step.operation_type,
                "dependencies": list(step.dependencies),
                "output_indices": list(step.output_indices),
                "output_shape": list(step.output_shape),
            }
            for step in plan.steps
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def _binding_signature(value: Any) -> dict[str, Any]:
    shape = tuple(int(item) for item in getattr(value, "shape", ()))
    strides_value = getattr(value, "strides", None)
    if callable(strides_value):
        strides_value = strides_value()
    if strides_value is None and hasattr(value, "stride"):
        strides_value = value.stride()
    strides = None if strides_value is None else tuple(int(item) for item in strides_value)
    device = getattr(value, "device", "cpu")
    return {
        "shape": list(shape),
        "strides": None if strides is None else list(strides),
        "dtype": str(getattr(value, "dtype", type(value).__name__)),
        "device": str(device),
    }


def workload_key(
    graph: SymbolicGraph,
    bindings: Mapping[str, Any],
    backend: str,
    options: SymbolicPlannerOptions,
    policy: ProfileGuidedPolicy,
) -> str:
    """Return a stable shape/policy identity without hashing tensor values."""
    operations = []
    for operation in graph.operations.values():
        operations.append(
            {
                "type": type(operation).__name__,
                "name": operation.name,
                "dependencies": list(operation.dependencies),
                "output_indices": list(operation.output_indices),
            }
        )
    payload = {
        "indices": [
            (name, index.dimension, index.role.value)
            for name, index in graph.indices.items()
        ],
        "tensors": [
            (name, list(tensor.indices), list(graph.value_shape(name)))
            for name, tensor in graph.tensors.items()
        ],
        "operations": operations,
        "bindings": {
            name: _binding_signature(bindings[name]) for name in sorted(graph.tensors)
        },
        "backend": backend,
        "runtime_identity": _runtime_identity(bindings),
        "device_profile": _device_profile_identity(options.device_profile),
        "precision_bytes": options.precision_bytes,
        "max_intermediate_elements": options.max_intermediate_elements,
        "memory_budget_bytes": policy.memory_budget_bytes,
        "numerical_policy": (
            None if options.numerical_policy is None
            else options.numerical_policy.to_dict()
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _device_profile_identity(profile: Any) -> Any:
    if profile is None:
        return None
    stable_hash = getattr(profile, "stable_hash", None)
    if stable_hash is not None:
        return {"type": type(profile).__name__, "stable_hash": str(stable_hash)}
    try:
        value = asdict(profile)
    except TypeError:
        value = repr(profile)
    return {"type": type(profile).__name__, "value": value}


def _runtime_identity(bindings: Mapping[str, Any]) -> dict[str, Any]:
    identity: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
    }
    cuda_values = [
        value
        for value in bindings.values()
        if str(getattr(value, "device", "cpu")).startswith("cuda")
    ]
    if not cuda_values:
        return identity
    try:
        import torch

        device = cuda_values[0].device
        properties = torch.cuda.get_device_properties(device)
        identity.update(
            gpu_model=str(properties.name),
            compute_capability=f"{properties.major}.{properties.minor}",
            torch=str(torch.__version__),
            cuda=str(torch.version.cuda),
        )
        try:
            import triton
        except (ImportError, OSError):
            pass
        else:
            identity["triton"] = str(triton.__version__)
    except (ImportError, OSError, RuntimeError) as error:
        identity["cuda_identity_error"] = f"{type(error).__name__}: {error}"
    return identity


class ProfileGuidedReplanner:
    """Measure, screen, replan, validate, and retain the better existing plan."""

    def __init__(
        self,
        backend: Any,
        *,
        options: SymbolicPlannerOptions | None = None,
        policy: ProfileGuidedPolicy | None = None,
        cache: ProfileGuidedCache | None = None,
    ) -> None:
        self.backend = backend
        self.options = options or SymbolicPlannerOptions()
        self.policy = policy or ProfileGuidedPolicy()
        self.cache = cache or ProfileGuidedCache()
        if self.options.strategy not in {"greedy", "input-order"}:
            raise ProfileGuidedError(
                "profile-guided replanning supports the existing greedy and "
                "input-order strategies only"
            )

    def run(
        self,
        graph: SymbolicGraph,
        bindings: Mapping[str, Any],
        *,
        reference: Any,
        reference_name: str = "trusted_reference",
    ) -> ProfileGuidedResult:
        """Run one conservative feedback iteration for a repeated workload."""
        initial_plan = plan_symbolic_contractions(graph, self.options)
        self._check_memory(initial_plan)
        key = workload_key(graph, bindings, self.backend.name, self.options, self.policy)
        initial = self._measure(
            initial_plan, bindings, reference, reference_name, key
        )
        bottleneck = _identify_bottleneck(initial)
        self.cache.put(initial.observation)

        alternate_strategy = (
            "input-order" if initial_plan.strategy == "greedy" else "greedy"
        )
        candidate_options = replace(self.options, strategy=alternate_strategy)
        candidate_plan = plan_symbolic_contractions(graph, candidate_options)
        candidate_signature = plan_signature(candidate_plan)
        if candidate_signature == initial.observation.plan_signature:
            return self._result(
                initial,
                None,
                bottleneck,
                key,
                False,
                None,
                None,
                None,
                "replanning skipped: the alternate strategy produced the same plan",
            )

        memory_rejection = self._memory_rejection(candidate_plan)
        if memory_rejection is not None:
            return self._result(
                initial,
                None,
                bottleneck,
                key,
                False,
                None,
                None,
                None,
                f"replanning skipped: {memory_rejection}",
            )

        cached = self.cache.get(key, candidate_signature, self.backend.name)
        expected_source: str | None = None
        expected_improvement: float | None = None
        if cached is not None:
            expected_source = "validated candidate cache"
            expected_improvement = _relative_improvement(
                initial.observation.median_seconds, cached.median_seconds
            )
        elif (
            initial_plan.cost.estimated_runtime_seconds is not None
            and candidate_plan.cost.estimated_runtime_seconds is not None
            and initial_plan.cost.estimated_runtime_seconds > 0.0
        ):
            expected_source = (
                "device-profile runtime model "
                f"({candidate_plan.cost.runtime_prediction_source or 'unknown provenance'})"
            )
            expected_improvement = _relative_improvement(
                initial_plan.cost.estimated_runtime_seconds,
                candidate_plan.cost.estimated_runtime_seconds,
            )

        threshold = self.policy.minimum_expected_relative_improvement
        if expected_improvement is None:
            return self._result(
                initial,
                None,
                bottleneck,
                key,
                False,
                expected_source,
                None,
                None,
                "replanning skipped: no cached or device-profile runtime evidence "
                "exists for the alternate plan",
            )
        if expected_improvement < threshold:
            return self._result(
                initial,
                None,
                bottleneck,
                key,
                False,
                expected_source,
                expected_improvement,
                None,
                "replanning skipped: expected relative improvement "
                f"{expected_improvement:.6g} is below threshold {threshold:.6g}",
            )

        try:
            candidate = self._measure(
                candidate_plan, bindings, reference, reference_name, key
            )
        except Exception as error:
            return self._result(
                initial,
                None,
                bottleneck,
                key,
                True,
                expected_source,
                expected_improvement,
                None,
                f"kept {initial_plan.strategy!r}: candidate {candidate_plan.strategy!r} "
                f"failed execution or common validation: {type(error).__name__}: {error}",
            )
        self.cache.put(candidate.observation)
        measured_improvement = _relative_improvement(
            initial.observation.median_seconds,
            candidate.observation.median_seconds,
        )
        measured_threshold = self.policy.minimum_measured_relative_improvement
        if measured_improvement >= measured_threshold:
            return self._result(
                initial,
                candidate,
                bottleneck,
                key,
                True,
                expected_source,
                expected_improvement,
                measured_improvement,
                f"replanned to {candidate_plan.strategy!r}: measured relative "
                f"improvement {measured_improvement:.6g} meets threshold "
                f"{measured_threshold:.6g}; both plans passed identical constraints",
                selected=candidate_plan,
            )
        return self._result(
            initial,
            candidate,
            bottleneck,
            key,
            True,
            expected_source,
            expected_improvement,
            measured_improvement,
            f"kept {initial_plan.strategy!r}: candidate measured relative improvement "
            f"{measured_improvement:.6g} is below threshold {measured_threshold:.6g}",
        )

    def _measure(
        self,
        plan: SymbolicExecutionPlan,
        bindings: Mapping[str, Any],
        reference: Any,
        reference_name: str,
        key: str,
    ) -> MeasuredPlan:
        for _ in range(self.policy.warmup):
            self.backend.execute(plan.graph, bindings)
        samples: list[float] = []
        executions = []
        tolerance = (
            self.options.numerical_policy.maximum_relative_error
            if self.options.numerical_policy is not None
            else 1e-7
        )
        absolute = (
            self.options.numerical_policy.maximum_absolute_error
            if self.options.numerical_policy is not None
            and self.options.numerical_policy.maximum_absolute_error is not None
            else self.policy.absolute_tolerance
        )
        for _ in range(self.policy.repeats):
            execution = execute_with_trace(
                self.backend,
                plan,
                bindings,
                reference=reference,
                reference_name=reference_name,
                relative_tolerance=tolerance,
                absolute_tolerance=absolute,
                metadata={"profile_guided_workload_key": key},
            )
            if execution.trace.validation is None or not execution.trace.validation.passed:
                raise ProfileGuidedError(
                    f"plan {plan.strategy!r} failed the common numerical validation"
                )
            if self.options.numerical_policy is not None:
                assessment = assess_numerical_output(
                    _as_numpy(execution.value),
                    _as_numpy(reference),
                    self.options.numerical_policy,
                )
                if not assessment.passed:
                    raise ProfileGuidedError(
                        f"plan {plan.strategy!r} violated numerical policy: "
                        + "; ".join(assessment.rejection_reasons)
                    )
            duration = sum(
                event.duration_ns
                for event in execution.trace.events
                if event.kind == "operation"
            ) / 1_000_000_000.0
            duration = max(duration, np.finfo(float).tiny)
            samples.append(duration)
            executions.append(execution)
        measured_median = float(median(samples))
        representative_index = min(
            range(len(samples)), key=lambda index: abs(samples[index] - measured_median)
        )
        representative = executions[representative_index]
        validation = representative.trace.validation
        observation = PlanObservation(
            workload_key=key,
            strategy=plan.strategy,
            plan_signature=plan_signature(plan),
            backend=self.backend.name,
            median_seconds=measured_median,
            samples_seconds=tuple(samples),
            relative_error=None if validation is None else validation.relative_error,
            measured_at=datetime.now(timezone.utc).isoformat(),
            peak_memory_bytes=plan.cost.peak_memory_bytes,
        )
        return MeasuredPlan(plan, observation, representative.trace, representative.value)

    def _check_memory(self, plan: SymbolicExecutionPlan) -> None:
        rejection = self._memory_rejection(plan)
        if rejection is not None:
            raise ProfileGuidedError(rejection)

    def _memory_rejection(self, plan: SymbolicExecutionPlan) -> str | None:
        budget = self.policy.memory_budget_bytes
        if budget is not None and plan.cost.peak_memory_bytes > budget:
            return (
                f"plan {plan.strategy!r} estimated peak memory "
                f"{plan.cost.peak_memory_bytes} exceeds budget {budget} bytes"
            )
        return None

    def _result(
        self,
        initial: MeasuredPlan,
        candidate: MeasuredPlan | None,
        bottleneck: PredictionError,
        key: str,
        attempted: bool,
        expected_source: str | None,
        expected_improvement: float | None,
        measured_improvement: float | None,
        reason: str,
        *,
        selected: SymbolicExecutionPlan | None = None,
    ) -> ProfileGuidedResult:
        selected_plan = selected or initial.plan
        numerical = (
            None if self.options.numerical_policy is None
            else self.options.numerical_policy.to_dict()
        )
        return ProfileGuidedResult(
            selected_plan,
            initial,
            candidate,
            bottleneck,
            key,
            attempted,
            selected_plan.strategy,
            expected_source,
            expected_improvement,
            measured_improvement,
            reason,
            {
                "memory_budget_bytes": self.policy.memory_budget_bytes,
                "max_intermediate_elements": self.options.max_intermediate_elements,
                "numerical_policy": numerical,
                "absolute_tolerance": self.policy.absolute_tolerance,
            },
        )


def _relative_improvement(baseline: float, candidate: float) -> float:
    if baseline <= 0.0:
        return 0.0
    return (baseline - candidate) / baseline


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _identify_bottleneck(measured: MeasuredPlan) -> PredictionError:
    events = {
        event.name: event
        for event in measured.trace.events
        if event.kind == "operation"
    }
    candidates = []
    for step in measured.plan.steps:
        event = events.get(step.name)
        if event is None:
            continue
        observed = event.duration_ns / 1_000_000_000.0
        predicted = step.estimated_runtime_seconds
        if predicted is None:
            candidates.append((observed, step.name, observed, None, None, None))
        else:
            absolute = abs(observed - predicted)
            relative = absolute / predicted if predicted > 0.0 else None
            candidates.append((absolute, step.name, observed, predicted, absolute, relative))
    if not candidates:
        raise ProfileGuidedError("execution trace contains no operation measurements")
    _, name, observed, predicted, absolute, relative = max(
        candidates, key=lambda item: (item[0], item[1])
    )
    if predicted is None:
        return PredictionError(
            name,
            "dominant_measured_bottleneck",
            observed,
            None,
            None,
            None,
            "no per-step runtime prediction was available; selected the longest "
            "measured operation",
        )
    return PredictionError(
        name,
        "largest_prediction_error",
        observed,
        predicted,
        absolute,
        relative,
        "selected the operation with the largest absolute difference between "
        "trace duration and planner prediction",
    )


__all__ = [
    "PROFILE_GUIDED_CACHE_SCHEMA",
    "PROFILE_GUIDED_CACHE_SCHEMA_VERSION",
    "PROFILE_GUIDED_CACHE_VERSION",
    "PROFILE_GUIDED_REPORT_SCHEMA",
    "PROFILE_GUIDED_REPORT_SCHEMA_VERSION",
    "MeasuredPlan",
    "PlanObservation",
    "PredictionError",
    "ProfileGuidedCache",
    "ProfileGuidedError",
    "ProfileGuidedPolicy",
    "ProfileGuidedReplanner",
    "ProfileGuidedResult",
    "plan_signature",
    "workload_key",
]
