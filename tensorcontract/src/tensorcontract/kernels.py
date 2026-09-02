"""Backend-neutral kernel candidate descriptions and deterministic selection.

This module records compatibility and policy decisions only.  It does not
benchmark kernels, import optional runtimes, or change backend execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .numerics import NumericalPolicy, normalize_dtype
from .symbolics.ir import ContractionNode, SymbolicGraph


class KernelSelectionError(ValueError):
    """Raised when a request or registry cannot produce a valid candidate."""


@dataclass(frozen=True, slots=True)
class PrecisionPolicy:
    """Allowed storage dtypes for a kernel decision.

    Candidate and requested dtypes must still match exactly.  The registry
    never inserts an implicit precision conversion.
    """

    name: str = "exact"
    allowed_dtypes: tuple[str, ...] = ()
    relative_tolerance: float = 1e-5
    absolute_tolerance: float = 1e-7

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("precision policy name cannot be empty")
        if len(set(self.allowed_dtypes)) != len(self.allowed_dtypes):
            raise ValueError("precision policy dtypes must be unique")
        if self.relative_tolerance < 0.0 or self.absolute_tolerance < 0.0:
            raise ValueError("precision tolerances cannot be negative")

    def permits(self, dtype: str) -> bool:
        """Return whether *dtype* is admitted by this policy."""
        return not self.allowed_dtypes or dtype in self.allowed_dtypes


@dataclass(frozen=True, slots=True)
class KernelCandidate:
    """One implementation that may execute a class of operations."""

    candidate_id: str
    operation: str
    backend: str
    dtype: str
    layouts: tuple[str, ...] = ("contiguous",)
    workspace_bytes: int = 0
    deterministic: bool = True
    device_types: tuple[str, ...] = ("cpu",)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("candidate_id", "operation", "backend", "dtype"):
            if not getattr(self, field_name):
                raise ValueError(f"{field_name} cannot be empty")
        if self.workspace_bytes < 0:
            raise ValueError("workspace_bytes cannot be negative")
        if not self.layouts:
            raise ValueError("a candidate must support at least one layout")
        if not self.device_types:
            raise ValueError("a candidate must support at least one device type")


@dataclass(frozen=True, slots=True)
class KernelRequest:
    """Operation requirements used to filter and rank kernel candidates."""

    operation: str
    dtype: str
    input_shapes: tuple[tuple[int, ...], ...]
    output_shape: tuple[int, ...]
    layouts: tuple[str, ...]
    device_type: str = "cpu"
    live_memory_bytes: int = 0
    memory_budget_bytes: int | None = None
    precision_policy: PrecisionPolicy = field(default_factory=PrecisionPolicy)
    numerical_policy: NumericalPolicy | None = None
    deterministic_required: bool = False
    available_backends: tuple[str, ...] = ("numpy",)
    backend_preference: tuple[str, ...] = ("numpy", "torch")
    metadata: Mapping[str, Any] = field(default_factory=dict)
    selection_objective: str = "default"
    energy_profile: Any | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.operation or not self.dtype or not self.device_type:
            raise ValueError("operation, dtype, and device_type cannot be empty")
        if len(self.layouts) != len(self.input_shapes):
            raise ValueError("one input layout is required for each input shape")
        if any(any(dimension < 1 for dimension in shape) for shape in self.input_shapes):
            raise ValueError("input dimensions must be positive")
        if any(dimension < 1 for dimension in self.output_shape):
            raise ValueError("output dimensions must be positive")
        if self.live_memory_bytes < 0:
            raise ValueError("live_memory_bytes cannot be negative")
        if self.memory_budget_bytes is not None and self.memory_budget_bytes < 0:
            raise ValueError("memory_budget_bytes cannot be negative")
        if self.numerical_policy is not None and normalize_dtype(self.dtype) != (
            self.numerical_policy.storage_dtype
        ):
            raise ValueError(
                f"request dtype {self.dtype!r} does not match numerical-policy storage "
                f"dtype {self.numerical_policy.storage_dtype!r}"
            )
        if self.selection_objective not in ("default", "energy"):
            raise ValueError("selection_objective must be 'default' or 'energy'")
        if self.selection_objective == "energy" and self.energy_profile is None:
            raise ValueError("energy selection requires an energy_profile")

    @property
    def requires_determinism(self) -> bool:
        return self.deterministic_required or bool(
            self.numerical_policy is not None and self.numerical_policy.deterministic
        )

    @classmethod
    def from_contraction(
        cls,
        graph: SymbolicGraph,
        operation_name: str,
        *,
        dtype: str,
        layouts: tuple[str, ...],
        device_type: str = "cpu",
        live_memory_bytes: int = 0,
        memory_budget_bytes: int | None = None,
        precision_policy: PrecisionPolicy | None = None,
        numerical_policy: NumericalPolicy | None = None,
        deterministic_required: bool = False,
        available_backends: tuple[str, ...] = ("numpy",),
        backend_preference: tuple[str, ...] = ("numpy", "torch"),
        selection_objective: str = "default",
        energy_profile: Any | None = None,
    ) -> "KernelRequest":
        """Build a request from an existing symbolic contraction node."""
        operation = graph.operations.get(operation_name)
        if not isinstance(operation, ContractionNode):
            raise KernelSelectionError(f"{operation_name!r} is not a contraction operation")
        return cls(
            operation="contraction",
            dtype=dtype,
            input_shapes=tuple(graph.value_shape(name) for name in operation.inputs),
            output_shape=graph.value_shape(operation_name),
            layouts=layouts,
            device_type=device_type,
            live_memory_bytes=live_memory_bytes,
            memory_budget_bytes=memory_budget_bytes,
            precision_policy=precision_policy or PrecisionPolicy(),
            numerical_policy=numerical_policy,
            deterministic_required=deterministic_required,
            available_backends=available_backends,
            backend_preference=backend_preference,
            metadata={"source_operation": operation_name},
            selection_objective=selection_objective,
            energy_profile=energy_profile,
        )


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """Compatibility result for one candidate and one request."""

    candidate: KernelCandidate
    compatible: bool
    rejection_reasons: tuple[str, ...]
    compatibility_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class KernelSelection:
    """Selected candidate plus the complete inspectable decision record."""

    candidate: KernelCandidate
    reason: str
    evaluations: tuple[CandidateEvaluation, ...]


class KernelCandidateRegistry:
    """Insertion-stable registry with policy-based, non-autotuned selection."""

    def __init__(self) -> None:
        self._candidates: dict[str, KernelCandidate] = {}

    @property
    def candidates(self) -> tuple[KernelCandidate, ...]:
        return tuple(self._candidates.values())

    def register(self, candidate: KernelCandidate) -> None:
        if candidate.candidate_id in self._candidates:
            raise ValueError(f"candidate {candidate.candidate_id!r} is already registered")
        self._candidates[candidate.candidate_id] = candidate

    def evaluate(self, request: KernelRequest) -> tuple[CandidateEvaluation, ...]:
        return tuple(self._evaluate_candidate(candidate, request) for candidate in self.candidates)

    def valid_candidates(self, request: KernelRequest) -> tuple[KernelCandidate, ...]:
        """Return compatible candidates in stable registration order."""
        return tuple(
            evaluation.candidate
            for evaluation in self.evaluate(request)
            if evaluation.compatible
        )

    def select(self, request: KernelRequest) -> KernelSelection:
        """Select by explicit backend preference, workspace, then stable ID."""
        evaluations = self.evaluate(request)
        valid = [evaluation.candidate for evaluation in evaluations if evaluation.compatible]
        if not valid:
            details = "; ".join(
                f"{evaluation.candidate.candidate_id}: "
                + ", ".join(evaluation.rejection_reasons)
                for evaluation in evaluations
            ) or "registry is empty"
            raise KernelSelectionError(f"no compatible kernel candidate: {details}")

        preference = {backend: index for index, backend in enumerate(request.backend_preference)}
        fallback_rank = len(preference)
        def default_key(candidate: KernelCandidate):
            return (
                preference.get(candidate.backend, fallback_rank),
                candidate.workspace_bytes,
                candidate.candidate_id,
            )

        if request.selection_objective == "energy":
            shapes = (*request.input_shapes, request.output_shape)
            measured = {
                candidate.candidate_id: record
                for candidate in valid
                if (record := request.energy_profile.find_record(
                    candidate_id=candidate.candidate_id,
                    dtype=request.dtype,
                    shapes=shapes,
                )) is not None
            }
            if measured:
                selected = min(
                    (candidate for candidate in valid if candidate.candidate_id in measured),
                    key=lambda candidate: (
                        measured[candidate.candidate_id].energy_per_execution_j,
                        *default_key(candidate),
                    ),
                )
                energy = measured[selected.candidate_id].energy_per_execution_j
                return KernelSelection(
                    selected,
                    f"selected {selected.candidate_id!r}: exact calibrated energy "
                    f"{energy:.9g} J/execution was lowest among {len(measured)} "
                    "compatible calibrated candidates; ties use default ordering",
                    evaluations,
                )
            selected = min(valid, key=default_key)
            return KernelSelection(
                selected,
                f"selected {selected.candidate_id!r} by default deterministic ordering: "
                "energy objective requested, but no compatible candidate had an exact "
                "valid candidate/dtype/shape calibration match",
                evaluations,
            )

        selected = min(valid, key=default_key)
        rank_reason = (
            f"selected {selected.candidate_id!r}: backend {selected.backend!r} has "
            f"preference rank {preference.get(selected.backend, fallback_rank)}; "
            f"workspace={selected.workspace_bytes} bytes; ties use stable candidate_id order. "
            "No runtime autotuning was performed."
        )
        return KernelSelection(selected, rank_reason, evaluations)

    @staticmethod
    def _evaluate_candidate(
        candidate: KernelCandidate,
        request: KernelRequest,
    ) -> CandidateEvaluation:
        rejected: list[str] = []
        accepted: list[str] = []

        if candidate.operation != request.operation:
            rejected.append(
                f"operation {candidate.operation!r} does not match {request.operation!r}"
            )
        else:
            accepted.append(f"operation {request.operation!r} is supported")

        if candidate.backend not in request.available_backends:
            rejected.append(f"backend {candidate.backend!r} is not declared available")
        else:
            accepted.append(f"backend {candidate.backend!r} is declared available")

        if request.device_type not in candidate.device_types:
            rejected.append(f"device {request.device_type!r} is unsupported")
        else:
            accepted.append(f"device {request.device_type!r} is supported")

        if candidate.dtype != request.dtype:
            rejected.append(
                f"dtype {candidate.dtype!r} does not exactly match requested {request.dtype!r}"
            )
        elif not request.precision_policy.permits(candidate.dtype):
            rejected.append(
                f"precision policy {request.precision_policy.name!r} rejects {candidate.dtype!r}"
            )
        else:
            accepted.append(
                f"dtype {candidate.dtype!r} satisfies exact matching and precision policy "
                f"{request.precision_policy.name!r}"
            )

        unsupported_layouts = tuple(
            layout for layout in request.layouts if layout not in candidate.layouts
        )
        if unsupported_layouts:
            rejected.append(f"unsupported input layouts {unsupported_layouts!r}")
        else:
            accepted.append(f"input layouts {request.layouts!r} are supported")

        required_memory = request.live_memory_bytes + candidate.workspace_bytes
        if (
            request.memory_budget_bytes is not None
            and required_memory > request.memory_budget_bytes
        ):
            rejected.append(
                f"required memory {required_memory} exceeds budget "
                f"{request.memory_budget_bytes} bytes"
            )
        elif request.memory_budget_bytes is not None:
            accepted.append(
                f"required memory {required_memory} fits budget "
                f"{request.memory_budget_bytes} bytes"
            )
        else:
            accepted.append(f"workspace requirement is {candidate.workspace_bytes} bytes")

        if request.requires_determinism and not candidate.deterministic:
            rejected.append("deterministic execution is required")
        elif request.requires_determinism:
            accepted.append("candidate is declared deterministic")

        numerical = request.numerical_policy
        if numerical is not None:
            accumulation = candidate.metadata.get("accumulation_dtype")
            if accumulation is None:
                rejected.append(
                    "candidate does not declare an accumulation dtype required by the "
                    "numerical policy"
                )
            else:
                try:
                    normalized_accumulation = normalize_dtype(str(accumulation))
                except ValueError:
                    rejected.append(
                        f"candidate accumulation dtype {accumulation!r} is unsupported"
                    )
                else:
                    if normalized_accumulation != numerical.accumulation_dtype:
                        rejected.append(
                            f"accumulation dtype {normalized_accumulation!r} does not match "
                            f"required {numerical.accumulation_dtype!r}"
                        )
                    else:
                        accepted.append(
                            f"accumulation dtype {normalized_accumulation!r} matches policy"
                        )
            if request.device_type == "cuda" and not numerical.allow_tf32:
                may_use_tf32 = bool(candidate.metadata.get("may_use_tf32", False))
                tf32_disabled = request.metadata.get("tf32_enabled") is False
                if may_use_tf32 and not tf32_disabled:
                    rejected.append(
                        "TF32 is forbidden by the numerical policy and the candidate has "
                        "no explicit TF32-disabled execution configuration"
                    )
                else:
                    accepted.append("TF32 is disabled or unsupported by this candidate")

        constraints = candidate.metadata.get("compatibility_constraints", {})
        constraint_rejections_before = len(rejected)
        if not isinstance(constraints, Mapping):
            rejected.append("candidate compatibility constraints are malformed")
        else:
            known_constraints = {
                "requires_explicit_opt_in",
                "requires_aggregate_output",
                "maximum_work_items",
                "allowed_block_sizes",
                "input_ranks",
                "input_shape_suffixes",
                "required_output_shape",
            }
            unknown = tuple(sorted(set(constraints) - known_constraints))
            if unknown:
                rejected.append(f"unsupported candidate constraints {unknown!r}")
            if constraints.get("requires_explicit_opt_in") and not request.metadata.get(
                "explicit_opt_in", False
            ):
                rejected.append("candidate requires explicit opt-in")
            if constraints.get("requires_aggregate_output") and not request.metadata.get(
                "aggregate_output", False
            ):
                rejected.append("candidate supports aggregate output only")
            maximum = constraints.get("maximum_work_items")
            work_items = request.metadata.get("work_items")
            if maximum is not None:
                if not isinstance(work_items, int) or isinstance(work_items, bool):
                    rejected.append("request does not declare an integer work_items count")
                elif work_items > int(maximum):
                    rejected.append(
                        f"work_items {work_items} exceeds candidate maximum {int(maximum)}"
                    )
            allowed_blocks = constraints.get("allowed_block_sizes")
            block_size = request.metadata.get("block_size")
            if allowed_blocks is not None and block_size not in tuple(allowed_blocks):
                rejected.append(
                    f"block_size {block_size!r} is not one of {tuple(allowed_blocks)!r}"
                )
            input_ranks = constraints.get("input_ranks")
            if input_ranks is not None and tuple(
                len(shape) for shape in request.input_shapes
            ) != tuple(input_ranks):
                rejected.append(
                    f"input ranks {tuple(len(shape) for shape in request.input_shapes)!r} "
                    f"do not match required {tuple(input_ranks)!r}"
                )
            suffixes = constraints.get("input_shape_suffixes")
            if suffixes is not None:
                normalized_suffixes = tuple(tuple(item) for item in suffixes)
                suffixes_match = len(normalized_suffixes) == len(request.input_shapes) and all(
                    len(shape) >= len(suffix) and shape[-len(suffix):] == suffix
                    for shape, suffix in zip(request.input_shapes, normalized_suffixes)
                )
                if not suffixes_match:
                    rejected.append(
                        f"input shapes {request.input_shapes!r} do not match required "
                        f"suffixes {normalized_suffixes!r}"
                    )
            required_output = constraints.get("required_output_shape")
            if required_output is not None and request.output_shape != tuple(required_output):
                rejected.append(
                    f"output shape {request.output_shape!r} does not match required "
                    f"{tuple(required_output)!r}"
                )
            if constraints and len(rejected) == constraint_rejections_before:
                accepted.append("declared workload-specific constraints are satisfied")

        return CandidateEvaluation(candidate, not rejected, tuple(rejected), tuple(accepted))


_GENERAL_DTYPES = ("float16", "float32", "float64", "complex64", "complex128")


def create_default_kernel_registry() -> KernelCandidateRegistry:
    """Create candidates for the repository's general NumPy and Torch paths.

    Availability is checked explicitly through :class:`KernelRequest`; this
    factory deliberately does not import PyTorch or probe a device.
    """
    registry = KernelCandidateRegistry()
    for dtype in _GENERAL_DTYPES:
        registry.register(KernelCandidate(
            candidate_id=f"numpy-einsum-{dtype}",
            operation="contraction",
            backend="numpy",
            dtype=dtype,
            layouts=("contiguous", "c-contiguous", "f-contiguous", "strided"),
            workspace_bytes=0,
            deterministic=True,
            device_types=("cpu",),
            metadata={
                "implementation": "numpy.einsum",
                "source": "src/tensorcontract/backends/numpy.py",
                "availability": "required",
                "accumulation_dtype": dtype,
                "may_use_tf32": False,
            },
        ))
        registry.register(KernelCandidate(
            candidate_id=f"torch-einsum-{dtype}",
            operation="contraction",
            backend="torch",
            dtype=dtype,
            layouts=("contiguous", "strided"),
            workspace_bytes=0,
            deterministic=False,
            device_types=("cpu", "cuda"),
            metadata={
                "implementation": "torch.einsum",
                "source": "src/tensorcontract/backends/torch.py",
                "availability": "optional",
                "determinism_note": "depends on runtime and device configuration",
                "accumulation_dtype": dtype,
                "may_use_tf32": True,
            },
        ))
    return registry


FUSED_QEC_MAX_SHOTS = (2**31 - 1) // 3
FUSED_QEC_BLOCK_SIZES = (64, 128, 256, 512)


def create_qec_trajectory_kernel_registry() -> KernelCandidateRegistry:
    """Create the evidence-gated registry for aggregate QEC trajectories.

    The Triton candidate is deliberately separate from the general contraction
    registry.  It is a workload-specific fused RNG/decode/reduction kernel and
    may be selected only after explicit opt-in and exact compatibility checks.
    """
    registry = KernelCandidateRegistry()
    registry.register(KernelCandidate(
        candidate_id="torch-eager-three-qubit-qec-float32",
        operation="qec-trajectory-aggregate",
        backend="torch",
        dtype="float32",
        layouts=("contiguous",),
        workspace_bytes=0,
        deterministic=False,
        device_types=("cuda",),
        metadata={
            "implementation": "vectorized PyTorch CUDA trajectory pipeline",
            "source": "src/tensorcontract/quantum/monte_carlo.py",
            "determinism_note": "fixed-seed reproducibility is tested; strict CUDA "
            "determinism depends on the runtime configuration",
            "compatibility_constraints": {
                "input_ranks": (2,),
                "input_shape_suffixes": ((4,),),
                "required_output_shape": (2,),
            },
        },
    ))
    registry.register(KernelCandidate(
        candidate_id="triton-fused-three-qubit-qec-float32",
        operation="qec-trajectory-aggregate",
        backend="triton",
        dtype="float32",
        layouts=("contiguous",),
        workspace_bytes=0,
        deterministic=True,
        device_types=("cuda",),
        metadata={
            "implementation": "fused RNG, decode, and aggregate reduction",
            "source": "src/tensorcontract/backends/triton.py",
            "evidence": "RTX 4060 Laptop GPU warm benchmark recorded in README.md",
            "determinism_note": "fixed seed and base-shot counter define each trajectory; "
            "integer counter atomics are order independent within the supported range",
            "compatibility_constraints": {
                "requires_explicit_opt_in": True,
                "requires_aggregate_output": True,
                "maximum_work_items": FUSED_QEC_MAX_SHOTS,
                "allowed_block_sizes": FUSED_QEC_BLOCK_SIZES,
                "input_ranks": (2,),
                "input_shape_suffixes": ((4,),),
                "required_output_shape": (2,),
            },
        },
    ))
    return registry


__all__ = [
    "CandidateEvaluation",
    "KernelCandidate",
    "KernelCandidateRegistry",
    "KernelRequest",
    "KernelSelection",
    "KernelSelectionError",
    "PrecisionPolicy",
    "create_default_kernel_registry",
    "create_qec_trajectory_kernel_registry",
    "FUSED_QEC_BLOCK_SIZES",
    "FUSED_QEC_MAX_SHOTS",
]
