"""Stable persistence and explanation for compiled symbolic execution plans."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from enum import Enum
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
from typing import Any

from ..numerics import NumericalPolicy
from ..device_profile import DeviceCalibrationProfile
from ..planner import HardwareProfile
from .ir import (
    ContractionNode,
    ElementwiseKind,
    ElementwiseNode,
    IndexRole,
    ReductionNode,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    TransposeNode,
)
from .planner import SymbolicExecutionPlan, SymbolicPlanCost, SymbolicPlanStep


PLAN_SCHEMA_NAME = "tensorcontract.symbolic_execution_plan"
PLAN_SCHEMA_VERSION = 1
PLAN_VERSION = "1.0"


class PlanSerializationError(ValueError):
    """Raised when a plan cannot be represented by the stable JSON schema."""


def _json_value(value: Any, *, path: str = "metadata") -> Any:
    """Return a deterministic JSON value or reject unstable objects."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PlanSerializationError(f"{path} contains a non-finite float")
        return value
    if isinstance(value, Enum):
        return _json_value(value.value, path=path)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key in sorted(value, key=str):
            if not isinstance(key, str):
                raise PlanSerializationError(f"{path} contains a non-string mapping key")
            result[key] = _json_value(value[key], path=f"{path}.{key}")
        return result
    if isinstance(value, (tuple, list)):
        return [
            _json_value(item, path=f"{path}[{position}]")
            for position, item in enumerate(value)
        ]
    raise PlanSerializationError(
        f"{path} contains unsupported value type {type(value).__qualname__}"
    )


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _software_metadata() -> dict[str, str]:
    try:
        package_version = version("tensorcontract")
    except PackageNotFoundError:
        package_version = "unknown (source tree not installed)"
    return {
        "python": platform.python_version(),
        "tensorcontract": package_version,
    }


def _graph_to_dict(graph: SymbolicGraph) -> dict[str, Any]:
    operations: list[dict[str, Any]] = []
    for operation in graph.operations.values():
        common = {
            "name": operation.name,
            "output_indices": list(operation.output_indices),
            "metadata": _json_value(operation.metadata, path=f"operation.{operation.name}"),
        }
        if isinstance(operation, ContractionNode):
            value = {"type": "contraction", "inputs": list(operation.inputs), **common}
        elif isinstance(operation, TransposeNode):
            value = {"type": "transpose", "input": operation.input, **common}
        elif isinstance(operation, ElementwiseNode):
            value = {
                "type": "elementwise",
                "inputs": list(operation.inputs),
                "operation": operation.operation.value,
                **common,
            }
        elif isinstance(operation, ReductionNode):
            value = {
                "type": "reduction",
                "input": operation.input,
                "reduced_indices": list(operation.reduced_indices),
                **common,
            }
        else:  # pragma: no cover - OperationNode is a closed union
            raise PlanSerializationError(
                f"unsupported operation type {type(operation).__qualname__}"
            )
        operations.append(value)
    return {
        "metadata": _json_value(graph.metadata, path="graph.metadata"),
        "indices": [
            {
                "name": index.name,
                "dimension": index.dimension,
                "role": index.role.value,
                "metadata": _json_value(index.metadata, path=f"index.{index.name}"),
            }
            for index in graph.indices.values()
        ],
        "tensors": [
            {
                "name": tensor.name,
                "indices": list(tensor.indices),
                "shape": None if tensor.shape is None else list(tensor.shape),
                "metadata": _json_value(tensor.metadata, path=f"tensor.{tensor.name}"),
            }
            for tensor in graph.tensors.values()
        ],
        "operations": operations,
    }


def _graph_from_dict(value: Mapping[str, Any]) -> SymbolicGraph:
    graph = SymbolicGraph(metadata=dict(value.get("metadata", {})))
    for item in value.get("indices", []):
        graph.add_index(
            SymbolicIndex(
                str(item["name"]),
                int(item["dimension"]),
                IndexRole(str(item["role"])),
                dict(item.get("metadata", {})),
            )
        )
    for item in value.get("tensors", []):
        shape = item.get("shape")
        graph.add_tensor(
            SymbolicTensor(
                str(item["name"]),
                tuple(str(index) for index in item["indices"]),
                None if shape is None else tuple(int(dimension) for dimension in shape),
                dict(item.get("metadata", {})),
            )
        )
    for item in value.get("operations", []):
        operation_type = item.get("type")
        common = {
            "name": str(item["name"]),
            "output_indices": tuple(str(index) for index in item["output_indices"]),
            "metadata": dict(item.get("metadata", {})),
        }
        if operation_type == "contraction":
            operation = ContractionNode(
                inputs=tuple(str(name) for name in item["inputs"]), **common
            )
        elif operation_type == "transpose":
            operation = TransposeNode(input=str(item["input"]), **common)
        elif operation_type == "elementwise":
            operation = ElementwiseNode(
                inputs=tuple(str(name) for name in item["inputs"]),
                operation=ElementwiseKind(str(item["operation"])),
                **common,
            )
        elif operation_type == "reduction":
            operation = ReductionNode(
                input=str(item["input"]),
                reduced_indices=tuple(str(index) for index in item["reduced_indices"]),
                **common,
            )
        else:
            raise PlanSerializationError(f"unsupported serialized operation {operation_type!r}")
        graph.add_operation(operation)
    graph.validate()
    return graph


def _step_to_dict(step: SymbolicPlanStep) -> dict[str, Any]:
    value = asdict(step)
    for key in ("dependencies", "output_indices", "output_shape"):
        value[key] = list(value[key])
    return _json_value(value, path=f"step.{step.name}")


def _step_from_dict(value: Mapping[str, Any]) -> SymbolicPlanStep:
    converted = dict(value)
    for key in ("dependencies", "output_indices", "output_shape"):
        converted[key] = tuple(converted[key])
    return SymbolicPlanStep(**converted)


def _cost_from_dict(value: Mapping[str, Any]) -> SymbolicPlanCost:
    return SymbolicPlanCost(**{field.name: value[field.name] for field in fields(SymbolicPlanCost)})


def _profile_to_dict(
    value: HardwareProfile | DeviceCalibrationProfile | None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, DeviceCalibrationProfile):
        return {"type": "calibration", "value": value.to_dict()}
    return {"type": "hardware", "value": asdict(value)}


def _profile_from_dict(
    value: Mapping[str, Any] | None,
) -> HardwareProfile | DeviceCalibrationProfile | None:
    if value is None:
        return None
    profile_type = value.get("type", "hardware")
    payload = value.get("value", value)
    if profile_type == "calibration":
        return DeviceCalibrationProfile.from_dict(dict(payload))
    if profile_type != "hardware":
        raise PlanSerializationError(f"unsupported device profile type {profile_type!r}")
    return HardwareProfile(
        **{field.name: payload[field.name] for field in fields(HardwareProfile)}
    )


@dataclass(frozen=True)
class PlanComparison:
    """Small structural comparison that never executes either plan."""

    same_hash: bool
    same_contraction_order: bool
    same_backend: bool
    same_precision_policy: bool
    same_estimated_costs: bool
    differences: tuple[str, ...]

    @property
    def equivalent(self) -> bool:
        return self.same_hash


@dataclass(frozen=True)
class CompiledPlanArtifact:
    """A versioned symbolic plan plus the context needed to reproduce it."""

    plan: SymbolicExecutionPlan
    selected_backend: str
    backend_selection_reason: str
    slicing_decisions: tuple[dict[str, Any], ...]
    layouts: dict[str, str]
    dtype_policy: dict[str, Any]
    memory_budget_bytes: int | None
    numerical_tolerance: float | None
    device_metadata: dict[str, Any]
    software_metadata: dict[str, Any]
    plan_version: str = PLAN_VERSION

    def __post_init__(self) -> None:
        if not self.selected_backend or not self.backend_selection_reason:
            raise PlanSerializationError("backend name and selection reason are required")
        if self.memory_budget_bytes is not None and self.memory_budget_bytes < 1:
            raise PlanSerializationError("memory budget must be positive when configured")
        if self.numerical_tolerance is not None and (
            not math.isfinite(self.numerical_tolerance) or self.numerical_tolerance < 0.0
        ):
            raise PlanSerializationError("numerical tolerance must be finite and nonnegative")
        if self.plan_version != PLAN_VERSION:
            raise PlanSerializationError(f"unsupported plan version {self.plan_version!r}")
        self.plan.validate()

    @classmethod
    def from_plan(
        cls,
        plan: SymbolicExecutionPlan,
        *,
        selected_backend: str = "unspecified",
        backend_selection_reason: str = "backend selection was not recorded",
        slicing_decisions: Sequence[Mapping[str, Any]] = (),
        layouts: Mapping[str, str] | None = None,
        dtype_policy: Mapping[str, Any] | None = None,
        numerical_policy: NumericalPolicy | None = None,
        numerical_decisions: Sequence[str] = (),
        memory_budget_bytes: int | None = None,
        numerical_tolerance: float | None = None,
        device_metadata: Mapping[str, Any] | None = None,
        software_metadata: Mapping[str, Any] | None = None,
    ) -> "CompiledPlanArtifact":
        if numerical_policy is None:
            numerical_policy = plan.numerical_policy
        elif plan.numerical_policy is not None and numerical_policy != plan.numerical_policy:
            raise PlanSerializationError(
                "artifact NumericalPolicy differs from the policy carried by the plan"
            )
        if dtype_policy is not None and numerical_policy is not None:
            raise PlanSerializationError(
                "pass either dtype_policy or numerical_policy, not both"
            )
        if numerical_decisions and numerical_policy is None:
            raise PlanSerializationError(
                "numerical decision records require a NumericalPolicy"
            )
        if numerical_policy is not None and numerical_policy.storage_bytes != (
            plan.precision_bytes
        ):
            raise PlanSerializationError(
                f"numerical-policy storage dtype {numerical_policy.storage_dtype!r} uses "
                f"{numerical_policy.storage_bytes} bytes but the plan costs use "
                f"{plan.precision_bytes} bytes"
            )
        configured_dtype_policy: dict[str, Any]
        if numerical_policy is not None:
            configured_dtype_policy = {
                "policy": "numerical",
                "precision_bytes": plan.precision_bytes,
                **numerical_policy.to_dict(),
                "decision_log": [str(item) for item in numerical_decisions],
            }
            if numerical_tolerance is None:
                numerical_tolerance = numerical_policy.maximum_relative_error
            elif numerical_tolerance != numerical_policy.maximum_relative_error:
                raise PlanSerializationError(
                    "numerical_tolerance conflicts with NumericalPolicy.maximum_relative_error"
                )
        else:
            configured_dtype_policy = dict(
                dtype_policy
                or {
                    "policy": "fixed-width",
                    "precision_bytes": plan.precision_bytes,
                    "dtype": "unspecified",
                }
            )
        known_layouts = {
            name: str(value.metadata.get("layout", "unknown"))
            for name, value in (
                *plan.graph.tensors.items(),
                *plan.graph.operations.items(),
            )
        }
        if layouts is not None:
            known_layouts.update({str(name): str(layout) for name, layout in layouts.items()})
        profile = plan.device_profile
        default_device_metadata: dict[str, Any] = (
            {"device": "unspecified", "profile_attached": False}
            if profile is None
            else {**asdict(profile), "profile_attached": True}
        )
        return cls(
            plan=plan,
            selected_backend=selected_backend,
            backend_selection_reason=backend_selection_reason,
            slicing_decisions=tuple(
                dict(_json_value(decision, path="slicing_decision"))
                for decision in slicing_decisions
            ),
            layouts=known_layouts,
            dtype_policy=configured_dtype_policy,
            memory_budget_bytes=memory_budget_bytes,
            numerical_tolerance=numerical_tolerance,
            device_metadata=dict(device_metadata or default_device_metadata),
            software_metadata=dict(software_metadata or _software_metadata()),
        )

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_name": PLAN_SCHEMA_NAME,
            "schema_version": PLAN_SCHEMA_VERSION,
            "plan_version": self.plan_version,
            "input_network_metadata": _json_value(
                self.plan.metadata.get("input_network_metadata", {}),
                path="input_network_metadata",
            ),
            "graph": _graph_to_dict(self.plan.graph),
            "planner": {
                "strategy": self.plan.strategy,
                "fallback_used": self.plan.fallback_used,
                "fallback_reason": self.plan.fallback_reason,
                "max_intermediate_elements": self.plan.max_intermediate_elements,
                "metadata": _json_value(self.plan.metadata, path="plan.metadata"),
            },
            "contraction_order": [step.name for step in self.plan.steps],
            "steps": [_step_to_dict(step) for step in self.plan.steps],
            "estimated_costs": _json_value(asdict(self.plan.cost), path="estimated_costs"),
            "slicing_decisions": _json_value(
                self.slicing_decisions, path="slicing_decisions"
            ),
            "layouts": _json_value(self.layouts, path="layouts"),
            "dtype_precision_policy": _json_value(
                self.dtype_policy, path="dtype_precision_policy"
            ),
            "selected_backend": self.selected_backend,
            "backend_selection_reason": self.backend_selection_reason,
            "memory_budget_bytes": self.memory_budget_bytes,
            "numerical_tolerance": self.numerical_tolerance,
            "input_device": self.plan.input_device,
            "output_device": self.plan.output_device,
            "device_profile": (
                _json_value(
                    _profile_to_dict(self.plan.device_profile), path="device_profile"
                )
            ),
            "device_metadata": _json_value(self.device_metadata, path="device_metadata"),
            "software_metadata": _json_value(
                self.software_metadata, path="software_metadata"
            ),
            "value_provenance": {
                "estimated": [
                    "flops",
                    "bytes_read",
                    "bytes_written",
                    "temporary_bytes",
                    "arithmetic_intensity",
                    "peak_live_memory",
                    "kernel_count",
                    "host_device_transfer_bytes",
                    "layout_transformation_cost",
                    "runtime",
                ],
                "measured": [],
                "note": "A saved plan is not an execution trace and contains no measurements.",
            },
        }

    @property
    def stable_hash(self) -> str:
        return sha256(_canonical_json(self._payload()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        return {**payload, "stable_hash": self.stable_hash}

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False
        )

    def write_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return output

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CompiledPlanArtifact":
        if value.get("schema_name") != PLAN_SCHEMA_NAME:
            raise PlanSerializationError(f"unsupported plan schema {value.get('schema_name')!r}")
        if value.get("schema_version") != PLAN_SCHEMA_VERSION:
            raise PlanSerializationError(
                f"unsupported plan schema version {value.get('schema_version')!r}"
            )
        graph = _graph_from_dict(value["graph"])
        planner = value["planner"]
        serialized_dtype_policy = dict(value["dtype_precision_policy"])
        numerical_policy = (
            NumericalPolicy.from_dict(serialized_dtype_policy)
            if serialized_dtype_policy.get("policy") == "numerical"
            else None
        )
        plan = SymbolicExecutionPlan(
            graph=graph,
            steps=tuple(_step_from_dict(step) for step in value["steps"]),
            cost=_cost_from_dict(value["estimated_costs"]),
            strategy=str(planner["strategy"]),
            precision_bytes=int(value["dtype_precision_policy"]["precision_bytes"]),
            max_intermediate_elements=(
                None
                if planner.get("max_intermediate_elements") is None
                else int(planner["max_intermediate_elements"])
            ),
            device_profile=_profile_from_dict(value.get("device_profile")),
            input_device=value.get("input_device"),
            output_device=value.get("output_device"),
            numerical_policy=numerical_policy,
            fallback_used=bool(planner["fallback_used"]),
            fallback_reason=planner.get("fallback_reason"),
            metadata=dict(planner.get("metadata", {})),
        )
        artifact = cls(
            plan=plan,
            selected_backend=str(value["selected_backend"]),
            backend_selection_reason=str(value["backend_selection_reason"]),
            slicing_decisions=tuple(dict(item) for item in value["slicing_decisions"]),
            layouts={str(name): str(layout) for name, layout in value["layouts"].items()},
            dtype_policy=serialized_dtype_policy,
            memory_budget_bytes=(
                None
                if value.get("memory_budget_bytes") is None
                else int(value["memory_budget_bytes"])
            ),
            numerical_tolerance=(
                None
                if value.get("numerical_tolerance") is None
                else float(value["numerical_tolerance"])
            ),
            device_metadata=dict(value["device_metadata"]),
            software_metadata=dict(value["software_metadata"]),
            plan_version=str(value["plan_version"]),
        )
        expected_hash = value.get("stable_hash")
        if expected_hash != artifact.stable_hash:
            raise PlanSerializationError("serialized plan hash does not match its contents")
        return artifact

    @classmethod
    def from_json(cls, payload: str) -> "CompiledPlanArtifact":
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise PlanSerializationError("compiled plan JSON must contain an object")
        return cls.from_dict(value)

    @classmethod
    def read_json(cls, path: str | Path) -> "CompiledPlanArtifact":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def compare(self, other: "CompiledPlanArtifact") -> PlanComparison:
        order = tuple(step.name for step in self.plan.steps)
        other_order = tuple(step.name for step in other.plan.steps)
        checks = {
            "contraction order differs": order == other_order,
            "selected backend differs": self.selected_backend == other.selected_backend,
            "dtype/precision policy differs": self.dtype_policy == other.dtype_policy,
            "estimated costs differ": self.plan.cost == other.plan.cost,
            "memory budget differs": self.memory_budget_bytes == other.memory_budget_bytes,
            "numerical tolerance differs": (
                self.numerical_tolerance == other.numerical_tolerance
            ),
            "layouts differ": self.layouts == other.layouts,
            "slicing decisions differ": self.slicing_decisions == other.slicing_decisions,
        }
        same_hash = self.stable_hash == other.stable_hash
        differences = [label for label, same in checks.items() if not same]
        if not same_hash and not differences:
            differences.append("other serialized metadata differs")
        return PlanComparison(
            same_hash=same_hash,
            same_contraction_order=checks["contraction order differs"],
            same_backend=checks["selected backend differs"],
            same_precision_policy=checks["dtype/precision policy differs"],
            same_estimated_costs=checks["estimated costs differ"],
            differences=tuple(differences),
        )

    def explain(self) -> str:
        """Explain the recorded planner decision without executing the plan."""
        steps = self.plan.steps
        runtime_known = all(step.estimated_runtime_seconds is not None for step in steps)
        if steps:
            if runtime_known:
                cost_step = max(
                    steps, key=lambda step: step.estimated_runtime_seconds or 0.0
                )
                cost_detail = (
                    f"{cost_step.name} by modeled runtime "
                    f"({cost_step.estimated_runtime_seconds:.6g} s)"
                )
            else:
                cost_step = max(steps, key=lambda step: step.estimated_flops)
                cost_detail = f"{cost_step.name} by FLOPs ({cost_step.estimated_flops})"
            memory_step = max(
                steps, key=lambda step: step.estimated_peak_live_memory_bytes
            )
            memory_detail = (
                f"{memory_step.name} "
                f"({memory_step.estimated_peak_live_memory_bytes} bytes)"
            )
        else:
            cost_detail = "none; the plan has no operations"
            memory_detail = "none; the plan has no operations"
        if self.slicing_decisions:
            slicing_detail = (
                f"{len(self.slicing_decisions)} recorded slicing decision(s); "
                f"memory budget={self.memory_budget_bytes} bytes"
            )
        else:
            slicing_detail = (
                "none; the current planner performed no slicing"
                + (
                    f" under the {self.memory_budget_bytes}-byte memory budget"
                    if self.memory_budget_bytes is not None
                    else " and no byte memory budget was recorded"
                )
            )
        selection = str(
            self.plan.metadata.get(
                "selection_reason", f"deterministic {self.plan.strategy} strategy"
            )
        )
        if self.dtype_policy.get("policy") == "numerical":
            numerical_detail = (
                "Numerical policy: "
                f"storage={self.dtype_policy['storage_dtype']}, "
                f"accumulation={self.dtype_policy['accumulation_dtype']}, "
                f"maximum_relative_error={self.dtype_policy['maximum_relative_error']}, "
                f"deterministic={self.dtype_policy['deterministic']}, "
                f"TF32_allowed={self.dtype_policy.get('allow_tf32', False)}."
            )
            decisions = tuple(self.dtype_policy.get("decision_log", ()))
            numerical_decision_detail = (
                "Numerical candidate decisions: " + "; ".join(str(item) for item in decisions)
                if decisions
                else "Numerical candidate decisions: no candidate rejection was recorded."
            )
        else:
            numerical_detail = (
                f"Precision policy: {self.dtype_policy.get('policy', 'unspecified')}; "
                f"dtype={self.dtype_policy.get('dtype', 'unspecified')}."
            )
            numerical_decision_detail = (
                "Numerical candidate decisions: unavailable for the legacy precision policy."
            )
        return "\n".join(
            (
                f"Compiled plan {self.stable_hash[:16]} (version {self.plan_version})",
                f"Contraction order: selected because {selection}.",
                f"Dominant estimated cost: {cost_detail}.",
                f"Dominant estimated memory: {memory_detail}.",
                f"Slicing constraints: {slicing_detail}.",
                (
                    f"Backend: {self.selected_backend}; "
                    f"{self.backend_selection_reason}."
                ),
                numerical_detail,
                numerical_decision_detail,
                (
                    "Value provenance: costs and memory are analytical estimates; "
                    "this saved plan contains no measured values. Measured durations "
                    "belong to an ExecutionTrace produced only during execution."
                ),
            )
        )


__all__ = [
    "CompiledPlanArtifact",
    "PLAN_SCHEMA_NAME",
    "PLAN_SCHEMA_VERSION",
    "PLAN_VERSION",
    "PlanComparison",
    "PlanSerializationError",
]
