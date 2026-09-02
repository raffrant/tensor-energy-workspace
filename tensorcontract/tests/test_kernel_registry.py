"""Tests for backend-neutral kernel candidate filtering and selection."""

from __future__ import annotations

import pytest

from tensorcontract.kernels import (
    KernelCandidate,
    KernelCandidateRegistry,
    KernelRequest,
    KernelSelectionError,
    PrecisionPolicy,
    create_default_kernel_registry,
    create_qec_trajectory_kernel_registry,
)
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
)


def _contraction_graph() -> SymbolicGraph:
    graph = SymbolicGraph()
    graph.add_index(SymbolicIndex("i", 2, IndexRole.FREE))
    graph.add_index(SymbolicIndex("k", 3, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("j", 4, IndexRole.FREE))
    graph.add_tensor(SymbolicTensor("left", ("i", "k"), (2, 3)))
    graph.add_tensor(SymbolicTensor("right", ("k", "j"), (3, 4)))
    graph.add_operation(ContractionNode("result", ("left", "right"), ("i", "j")))
    return graph


def _request(**overrides: object) -> KernelRequest:
    values: dict[str, object] = {
        "operation": "contraction",
        "dtype": "complex64",
        "input_shapes": ((2, 3), (3, 4)),
        "output_shape": (2, 4),
        "layouts": ("contiguous", "contiguous"),
        "available_backends": ("numpy", "torch"),
    }
    values.update(overrides)
    return KernelRequest(**values)  # type: ignore[arg-type]


def test_default_registry_contains_only_general_existing_backends() -> None:
    registry = create_default_kernel_registry()

    assert {candidate.backend for candidate in registry.candidates} == {"numpy", "torch"}
    assert all(candidate.metadata["implementation"] for candidate in registry.candidates)
    assert not any(candidate.backend == "triton" for candidate in registry.candidates)


def test_contraction_produces_valid_candidates_and_explicit_selection() -> None:
    request = KernelRequest.from_contraction(
        _contraction_graph(),
        "result",
        dtype="complex64",
        layouts=("contiguous", "contiguous"),
        available_backends=("numpy", "torch"),
        backend_preference=("torch", "numpy"),
    )
    registry = create_default_kernel_registry()

    assert request.input_shapes == ((2, 3), (3, 4))
    assert request.output_shape == (2, 4)
    assert tuple(candidate.backend for candidate in registry.valid_candidates(request)) == (
        "numpy",
        "torch",
    )
    selection = registry.select(request)
    assert selection.candidate.backend == "torch"
    assert "preference rank 0" in selection.reason
    assert "No runtime autotuning was performed" in selection.reason


def test_deterministic_policy_conservatively_excludes_torch() -> None:
    registry = create_default_kernel_registry()
    request = _request(deterministic_required=True)

    selection = registry.select(request)
    assert selection.candidate.backend == "numpy"
    torch_evaluation = next(
        item for item in selection.evaluations
        if item.candidate.candidate_id == "torch-einsum-complex64"
    )
    assert not torch_evaluation.compatible
    assert "deterministic execution is required" in torch_evaluation.rejection_reasons


def test_memory_budget_accounts_for_live_memory_and_workspace() -> None:
    registry = KernelCandidateRegistry()
    registry.register(KernelCandidate(
        "large-workspace", "contraction", "numpy", "float64", workspace_bytes=64
    ))
    registry.register(KernelCandidate(
        "no-workspace", "contraction", "numpy", "float64", workspace_bytes=0
    ))
    request = _request(
        dtype="float64",
        live_memory_bytes=100,
        memory_budget_bytes=150,
        available_backends=("numpy",),
    )

    assert [candidate.candidate_id for candidate in registry.valid_candidates(request)] == [
        "no-workspace"
    ]
    rejected = registry.evaluate(request)[0]
    assert "required memory 164 exceeds budget 150 bytes" in rejected.rejection_reasons


def test_precision_policy_and_exact_dtype_are_both_enforced() -> None:
    registry = create_default_kernel_registry()
    request = _request(
        precision_policy=PrecisionPolicy("fp64-only", ("float64", "complex128")),
    )

    with pytest.raises(KernelSelectionError, match="precision policy 'fp64-only' rejects"):
        registry.select(request)

    evaluations = registry.evaluate(_request())
    float_evaluation = next(
        item for item in evaluations
        if item.candidate.candidate_id == "numpy-einsum-float64"
    )
    assert any("does not exactly match" in reason for reason in float_evaluation.rejection_reasons)


def test_device_and_layout_compatibility_fail_with_readable_reasons() -> None:
    registry = create_default_kernel_registry()
    request = _request(
        device_type="cuda",
        layouts=("f-contiguous", "f-contiguous"),
        available_backends=("torch",),
    )

    with pytest.raises(KernelSelectionError) as caught:
        registry.select(request)
    message = str(caught.value)
    assert "device 'cuda' is unsupported" in message
    assert "unsupported input layouts" in message


def test_duplicate_candidate_and_non_contraction_are_rejected() -> None:
    registry = KernelCandidateRegistry()
    candidate = KernelCandidate("same", "contraction", "numpy", "float64")
    registry.register(candidate)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(candidate)

    with pytest.raises(KernelSelectionError, match="not a contraction"):
        KernelRequest.from_contraction(
            _contraction_graph(),
            "left",
            dtype="float64",
            layouts=("contiguous",),
        )


def _qec_request(
    *,
    input_shapes: tuple[tuple[int, ...], ...] = ((65_536, 4),),
    output_shape: tuple[int, ...] = (2,),
    **metadata_overrides: object,
) -> KernelRequest:
    metadata: dict[str, object] = {
        "work_items": 100_000,
        "aggregate_output": True,
        "block_size": 256,
        "explicit_opt_in": True,
    }
    metadata.update(metadata_overrides)
    return KernelRequest(
        operation="qec-trajectory-aggregate",
        dtype="float32",
        input_shapes=input_shapes,
        output_shape=output_shape,
        layouts=("contiguous",),
        device_type="cuda",
        available_backends=("torch", "triton"),
        backend_preference=("triton", "torch"),
        metadata=metadata,
    )


def test_measured_fused_qec_kernel_has_an_explicit_registry_entry() -> None:
    registry = create_qec_trajectory_kernel_registry()
    selection = registry.select(_qec_request())

    assert selection.candidate.candidate_id == (
        "triton-fused-three-qubit-qec-float32"
    )
    assert selection.candidate.deterministic
    assert selection.candidate.metadata["evidence"]
    assert "preference rank 0" in selection.reason


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"explicit_opt_in": False}, "explicit opt-in"),
        ({"aggregate_output": False}, "aggregate output only"),
        ({"work_items": (2**31 - 1) // 3 + 1}, "exceeds candidate maximum"),
        ({"block_size": 7}, "block_size 7"),
    ],
)
def test_fused_qec_constraints_select_safe_torch_fallback(
    overrides: dict[str, object], reason: str
) -> None:
    registry = create_qec_trajectory_kernel_registry()
    selection = registry.select(_qec_request(**overrides))

    assert selection.candidate.candidate_id == "torch-eager-three-qubit-qec-float32"
    triton = next(
        evaluation
        for evaluation in selection.evaluations
        if evaluation.candidate.backend == "triton"
    )
    assert any(reason in item for item in triton.rejection_reasons)


@pytest.mark.parametrize(
    ("input_shapes", "output_shape", "reason"),
    [
        (((65_536, 5),), (2,), "required suffixes"),
        (((2, 65_536, 4),), (2,), "input ranks"),
        (((65_536, 4),), (3,), "output shape"),
    ],
)
def test_fused_qec_shape_contract_is_enforced(
    input_shapes: tuple[tuple[int, ...], ...],
    output_shape: tuple[int, ...],
    reason: str,
) -> None:
    registry = create_qec_trajectory_kernel_registry()
    request = _qec_request(input_shapes=input_shapes, output_shape=output_shape)
    with pytest.raises(KernelSelectionError, match="no compatible kernel candidate"):
        registry.select(request)
    triton = next(
        evaluation
        for evaluation in registry.evaluate(request)
        if evaluation.candidate.backend == "triton"
    )
    assert any(reason in item for item in triton.rejection_reasons)
