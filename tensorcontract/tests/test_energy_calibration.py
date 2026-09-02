from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tensorcontract.energy_calibration import (
    CandidateEnergyProfile, CandidateEnergyRecord, EnergyCalibrationError,
    benchmark_candidate,
)
from tensorcontract.kernels import KernelCandidate, KernelCandidateRegistry, KernelRequest


def _measurement(*, energy=8.0, valid=True):
    def measure(execute, synchronize):
        synchronize()
        value = execute()
        synchronize()
        return SimpleNamespace(value=value, measurement=SimpleNamespace(
            energy_j=energy, valid=valid, duration_s=2.0,
            method="nvml_total_energy" if valid else "unavailable",
            sample_count=20, fallback_reason=None if valid else "mock invalid",
        ))
    return measure


def test_candidate_energy_measures_all_iterations_then_validates():
    calls = []
    record = benchmark_candidate(
        candidate_id="real-candidate", dtype="float32",
        shapes=((2, 2), (2, 2), (2, 2)), iterations=4,
        run=lambda: calls.append("run") or np.eye(2),
        synchronize=lambda: calls.append("sync"), to_numpy=np.asarray,
        reference=np.eye(2), measure=_measurement(), rtol=0, atol=0,
    )
    assert calls == ["sync", "run", "run", "run", "run", "sync"]
    assert record.measurement_valid
    assert record.energy_j == 8.0
    assert record.energy_per_execution_j == 2.0
    assert record.numerically_valid


def test_failed_post_measurement_validation_invalidates_energy():
    record = benchmark_candidate(
        candidate_id="bad", dtype="float32", shapes=((1,), (1,), (1,)),
        iterations=1, run=lambda: np.array([2.0]), synchronize=lambda: None,
        to_numpy=np.asarray, reference=np.array([1.0]),
        measure=_measurement(), rtol=0, atol=0,
    )
    assert not record.measurement_valid
    assert record.energy_j is None
    assert record.fallback_reason == "post-measurement numerical validation failed"


def test_profile_is_versioned_hashed_and_round_trips(tmp_path):
    record = benchmark_candidate(
        candidate_id="candidate", dtype="float32", shapes=((1,), (1,), (1,)),
        iterations=2, run=lambda: np.array([1.0]), synchronize=lambda: None,
        to_numpy=np.asarray, reference=np.array([1.0]),
        measure=_measurement(energy=4.0), rtol=0, atol=0,
    )
    profile = CandidateEnergyProfile(
        device={"gpu_model": "mock"}, generated_at="2026-09-02T00:00:00+00:00",
        records=(record,), metadata={"fixture": True},
    )
    restored = CandidateEnergyProfile.read_json(profile.write_json(tmp_path / "profile.json"))
    assert restored == profile
    value = profile.to_dict()
    value["device"] = {"gpu_model": "tampered"}
    with pytest.raises(EnergyCalibrationError, match="hash"):
        CandidateEnergyProfile.from_dict(value)


def _record(candidate_id: str, energy: float, *, shape: int = 2):
    return CandidateEnergyRecord(
        candidate_id=candidate_id, dtype="float32",
        shapes=((1, shape, shape), (1, shape, shape), (1, shape, shape)),
        iterations=10, energy_j=energy * 10, energy_per_execution_j=energy,
        duration_s=3.0, measurement_method="nvml_total_energy",
        measurement_valid=True, power_sample_count=50, fallback_reason=None,
        numerically_valid=True, maximum_absolute_error=0.0,
    )


def _selection_fixture():
    registry = KernelCandidateRegistry()
    registry.register(KernelCandidate(
        "preferred-but-hungry", "contraction", "preferred", "float32",
        device_types=("cuda",), deterministic=True,
    ))
    registry.register(KernelCandidate(
        "efficient", "contraction", "secondary", "float32",
        device_types=("cuda",), deterministic=True,
    ))
    fields = dict(
        operation="contraction", dtype="float32",
        input_shapes=((1, 2, 2), (1, 2, 2)), output_shape=(1, 2, 2),
        layouts=("contiguous", "contiguous"), device_type="cuda",
        available_backends=("preferred", "secondary"),
        backend_preference=("preferred", "secondary"),
    )
    return registry, fields


def test_no_profile_preserves_default_selection_behavior():
    registry, fields = _selection_fixture()
    selection = registry.select(KernelRequest(**fields))
    assert selection.candidate.candidate_id == "preferred-but-hungry"
    assert "preference rank 0" in selection.reason


def test_energy_objective_selects_lowest_exact_calibrated_energy():
    registry, fields = _selection_fixture()
    profile = CandidateEnergyProfile(
        device={"gpu_model": "mock"}, generated_at="2026-09-02T00:00:00+00:00",
        records=(_record("preferred-but-hungry", 4.0), _record("efficient", 1.0)),
        metadata={},
    )
    selection = registry.select(KernelRequest(
        **fields, selection_objective="energy", energy_profile=profile,
    ))
    assert selection.candidate.candidate_id == "efficient"
    assert "1 J/execution" in selection.reason


def test_energy_objective_does_not_apply_nearby_shape_calibration():
    registry, fields = _selection_fixture()
    profile = CandidateEnergyProfile(
        device={"gpu_model": "mock"}, generated_at="2026-09-02T00:00:00+00:00",
        records=(_record("efficient", 1.0, shape=4),), metadata={},
    )
    selection = registry.select(KernelRequest(
        **fields, selection_objective="energy", energy_profile=profile,
    ))
    assert selection.candidate.candidate_id == "preferred-but-hungry"
    assert "no compatible candidate had an exact" in selection.reason
