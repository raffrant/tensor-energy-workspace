"""CPU-only tests for measured batched-matmul kernel selection."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from tensorcontract.autotune import (
    AUTOTUNE_CACHE_SCHEMA,
    AutotuneCache,
    AutotuneError,
    BatchedMatmulAutotuner,
    CANONICAL_BATCHED_MATMUL_EQUATION,
    CandidateRunner,
    DeviceFingerprint,
    TuningKey,
)
from tensorcontract.kernels import (
    KernelCandidate,
    KernelCandidateRegistry,
    KernelRequest,
    PrecisionPolicy,
)


DEVICE = DeviceFingerprint(
    gpu_model="Synthetic GPU",
    compute_capability="9.9",
    cuda_version="12.test",
    library_versions={"mock": "1.0"},
)
STRIDES = ((6, 3, 1), (12, 4, 1))


def _registry() -> KernelCandidateRegistry:
    registry = KernelCandidateRegistry()
    registry.register(KernelCandidate(
        "candidate-a",
        "contraction",
        "mock",
        "float32",
        workspace_bytes=0,
        deterministic=True,
        device_types=("cuda",),
    ))
    registry.register(KernelCandidate(
        "candidate-b",
        "contraction",
        "mock",
        "float32",
        workspace_bytes=8,
        deterministic=True,
        device_types=("cuda",),
    ))
    registry.register(KernelCandidate(
        "over-budget",
        "contraction",
        "mock",
        "float32",
        workspace_bytes=80,
        deterministic=True,
        device_types=("cuda",),
    ))
    registry.register(KernelCandidate(
        "non-deterministic",
        "contraction",
        "mock",
        "float32",
        workspace_bytes=0,
        deterministic=False,
        device_types=("cuda",),
    ))
    return registry


def _request() -> KernelRequest:
    return KernelRequest(
        operation="contraction",
        dtype="float32",
        input_shapes=((2, 2, 3), (2, 3, 4)),
        output_shape=(2, 2, 4),
        layouts=("contiguous", "contiguous"),
        device_type="cuda",
        live_memory_bytes=100,
        memory_budget_bytes=150,
        precision_policy=PrecisionPolicy(
            "fp32-validated", ("float32",), relative_tolerance=1e-6, absolute_tolerance=1e-7
        ),
        deterministic_required=True,
        available_backends=("mock",),
    )


def _key() -> TuningKey:
    return TuningKey(
        device=DEVICE,
        shapes=((2, 2, 3), (2, 3, 4)),
        strides=STRIDES,
        dtype="float32",
        contraction_equation=CANONICAL_BATCHED_MATMUL_EQUATION,
        workspace_budget_bytes=50,
        precision_policy={"name": "fp32", "allowed_dtypes": ["float32"]},
        deterministic_required=True,
        candidate_ids=("candidate-a", "candidate-b"),
    )


@pytest.mark.parametrize(
    "changed",
    [
        replace(DEVICE, gpu_model="Different GPU"),
        replace(DEVICE, compute_capability="8.9"),
        replace(DEVICE, cuda_version="13.0"),
        replace(DEVICE, library_versions={"mock": "2.0"}),
    ],
)
def test_tuning_key_includes_complete_device_identity(changed: DeviceFingerprint) -> None:
    assert replace(_key(), device=changed).digest != _key().digest


def test_tuning_key_includes_workload_and_policy_fields() -> None:
    key = _key()
    variants = (
        replace(key, shapes=((3, 2, 3), (3, 3, 4))),
        replace(key, strides=((7, 3, 1), (12, 4, 1))),
        replace(key, dtype="float16"),
        replace(key, contraction_equation="bij,bjk->bik"),
        replace(key, workspace_budget_bytes=49),
        replace(key, precision_policy={"name": "mixed"}),
        replace(key, deterministic_required=False),
    )
    assert all(variant.digest != key.digest for variant in variants)


def test_measured_selection_persists_and_reuses_cache(tmp_path, monkeypatch) -> None:
    reference = np.arange(16, dtype=np.float32).reshape(2, 2, 4)
    calls = {"candidate-a": 0, "candidate-b": 0}

    def runner(candidate_id: str) -> CandidateRunner:
        def run() -> np.ndarray:
            calls[candidate_id] += 1
            return reference.copy()
        return CandidateRunner(candidate_id, run)

    cache_path = tmp_path / "autotune.json"
    tuner = BatchedMatmulAutotuner(_registry(), AutotuneCache(cache_path), warmup=0, repeats=2)
    measured = {
        "candidate-a": (2.0, (2.0, 2.0)),
        "candidate-b": (1.0, (1.0, 1.0)),
    }
    monkeypatch.setattr(tuner.harness, "measure", lambda item: measured[item.candidate_id])
    runners = {name: runner(name) for name in calls}

    first = tuner.tune(
        _request(),
        device=DEVICE,
        equation=CANONICAL_BATCHED_MATMUL_EQUATION,
        strides=STRIDES,
        runners=runners,
        reference=reference,
    )
    assert not first.cache_hit
    assert first.selected_candidate.candidate_id == "candidate-b"
    assert "candidate-a=2s" in first.reason
    assert "candidate-b=1s" in first.reason
    assert calls == {"candidate-a": 1, "candidate-b": 1}

    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["schema_name"] == AUTOTUNE_CACHE_SCHEMA
    assert len(payload["entries"]) == 1
    stored_key = next(iter(payload["entries"].values()))["key"]
    assert stored_key["workspace_budget_bytes"] == 50
    assert stored_key["device"]["gpu_model"] == "Synthetic GPU"

    second_tuner = BatchedMatmulAutotuner(_registry(), AutotuneCache(cache_path))
    second = second_tuner.tune(
        _request(),
        device=DEVICE,
        equation=CANONICAL_BATCHED_MATMUL_EQUATION,
        strides=STRIDES,
        runners=runners,
        reference=reference,
    )
    assert second.cache_hit
    assert second.selected_candidate.candidate_id == "candidate-b"
    assert calls == {"candidate-a": 1, "candidate-b": 1}


def test_invalid_candidates_are_never_measured(tmp_path, monkeypatch) -> None:
    reference = np.ones((2, 2, 4), dtype=np.float32)
    measured: list[str] = []
    tuner = BatchedMatmulAutotuner(_registry(), AutotuneCache(tmp_path / "cache.json"))

    def measure(item: CandidateRunner) -> tuple[float, tuple[float, ...]]:
        measured.append(item.candidate_id)
        return 1.0, (1.0,)

    monkeypatch.setattr(tuner.harness, "measure", measure)
    runners = {
        candidate_id: CandidateRunner(candidate_id, lambda: reference.copy())
        for candidate_id in (
            "candidate-a", "candidate-b", "over-budget", "non-deterministic"
        )
    }
    tuner.tune(
        _request(),
        device=DEVICE,
        equation=CANONICAL_BATCHED_MATMUL_EQUATION,
        strides=STRIDES,
        runners=runners,
        reference=reference,
    )
    assert measured == ["candidate-a", "candidate-b"]


def test_numerically_invalid_candidate_is_rejected_before_timing(
    tmp_path, monkeypatch
) -> None:
    reference = np.ones((2, 2, 4), dtype=np.float32)
    tuner = BatchedMatmulAutotuner(_registry(), AutotuneCache(tmp_path / "cache.json"))
    measured: list[str] = []

    def measure(item: CandidateRunner) -> tuple[float, tuple[float, ...]]:
        measured.append(item.candidate_id)
        return 1.0, (1.0,)

    monkeypatch.setattr(tuner.harness, "measure", measure)
    report = tuner.tune(
        _request(),
        device=DEVICE,
        equation=CANONICAL_BATCHED_MATMUL_EQUATION,
        strides=STRIDES,
        runners={
            "candidate-a": CandidateRunner("candidate-a", lambda: reference.copy()),
            "candidate-b": CandidateRunner("candidate-b", lambda: reference + 1.0),
        },
        reference=reference,
    )
    assert measured == ["candidate-a"]
    rejected = next(item for item in report.measurements if item.candidate_id == "candidate-b")
    assert not rejected.validated
    assert rejected.median_seconds is None
    assert rejected.rejection_reason == "numerical validation failed before timing"


def test_only_canonical_family_is_accepted(tmp_path) -> None:
    tuner = BatchedMatmulAutotuner(_registry(), AutotuneCache(tmp_path / "cache.json"))
    with pytest.raises(AutotuneError, match="only canonical batched matmul"):
        tuner.tune(
            _request(),
            device=DEVICE,
            equation="bij,bjk->bik",
            strides=STRIDES,
            runners={},
            reference=np.ones((2, 2, 4)),
        )
