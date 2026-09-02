"""CPU-safe device-profile persistence and cost-model calibration tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tensorcontract.device_profile import (
    CalibrationRecord,
    DeviceCalibrationProfile,
    DeviceProfileError,
    generate_device_profile,
)
from tensorcontract.planner import HardwareProfile
from tensorcontract.symbolics import (
    CompiledPlanArtifact,
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicPlannerOptions,
    SymbolicTensor,
    plan_symbolic_contractions,
)


TIMESTAMP = "2026-01-02T03:04:05+00:00"


def _matrix_graph(*, explicit_layout: bool = True) -> SymbolicGraph:
    graph = SymbolicGraph(metadata={"workload": "profile-test"})
    graph.add_index(SymbolicIndex("i", 2, IndexRole.FREE))
    graph.add_index(SymbolicIndex("k", 3, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("j", 4, IndexRole.FREE))
    metadata = {"layout": "c-contiguous"} if explicit_layout else {}
    graph.add_tensor(SymbolicTensor("left", ("i", "k"), (2, 3), metadata))
    graph.add_tensor(SymbolicTensor("right", ("k", "j"), (3, 4), metadata))
    graph.add_operation(
        ContractionNode(
            "result",
            ("left", "right"),
            ("i", "j"),
            metadata,
        )
    )
    return graph


def _calibrated_profile() -> DeviceCalibrationProfile:
    record = CalibrationRecord(
        operation_family="contraction",
        dtype="float64",
        shapes=((2, 3), (3, 4), (2, 4)),
        strides=((3, 1), (4, 1), (4, 1)),
        measured_latency_seconds=0.123,
        measured_bandwidth_bytes_per_second=1_000.0,
        benchmark_timestamp=TIMESTAMP,
        sample_count=10,
    )
    return DeviceCalibrationProfile(
        gpu_name="Synthetic GPU",
        compute_capability="9.9",
        cuda_version="test",
        library_versions={"torch": "test"},
        records=(record,),
        fallback_hardware=HardwareProfile(
            name="synthetic",
            bandwidth_bytes_s=100.0,
            peak_flops_s=100.0,
            device="cuda:0",
        ),
        generated_at=TIMESTAMP,
        generation_mode="cuda-calibrated",
        metadata={"fixture": True},
    )


def test_cpu_safe_profile_stores_analytical_records_and_round_trips(
    tmp_path: Path,
) -> None:
    fallback = HardwareProfile(
        name="explicit-analytical-test",
        bandwidth_bytes_s=100.0,
        peak_flops_s=200.0,
    )
    profile = generate_device_profile(
        dtype="float64",
        matrix_shapes=((2, 3, 4),),
        prefer_cuda=False,
        fallback_hardware=fallback,
        timestamp=TIMESTAMP,
    )

    assert profile.generation_mode == "analytical-only"
    assert not profile.calibrated
    assert profile.gpu_name is None
    assert profile.compute_capability is None
    assert profile.cuda_version is None
    assert profile.library_versions["numpy"]
    record = profile.records[0]
    assert record.dtype == "float64"
    assert record.operation_family == "contraction"
    assert record.shapes == ((2, 3), (3, 4), (2, 4))
    assert record.strides == ((3, 1), (4, 1), (4, 1))
    assert record.measured_latency_seconds is None
    assert record.measured_bandwidth_bytes_per_second is None
    assert record.analytical_latency_seconds == pytest.approx(2.08)
    assert record.benchmark_timestamp == TIMESTAMP

    restored = DeviceCalibrationProfile.from_json(profile.to_json())
    assert restored == profile
    assert restored.stable_hash == profile.stable_hash
    output = profile.write_json(tmp_path / "device-profile.json")
    assert DeviceCalibrationProfile.read_json(output) == profile


def test_exact_calibration_match_is_used_and_labeled() -> None:
    profile = _calibrated_profile()
    plan = plan_symbolic_contractions(
        _matrix_graph(),
        SymbolicPlannerOptions(precision_bytes=8, device_profile=profile),
    )
    step = plan.steps[0]

    assert step.estimated_runtime_seconds == pytest.approx(0.123)
    assert step.runtime_prediction_source == "calibrated"
    assert step.calibration_record_id == profile.records[0].record_id
    assert plan.cost.estimated_runtime_seconds == pytest.approx(0.123)
    assert plan.cost.runtime_prediction_source == "calibrated"


def test_shape_mismatch_uses_analytical_fallback_and_labels_it() -> None:
    plan = plan_symbolic_contractions(
        _matrix_graph(),
        SymbolicPlannerOptions(precision_bytes=4, device_profile=_calibrated_profile()),
    )
    step = plan.steps[0]

    assert step.calibration_record_id is None
    assert step.runtime_prediction_source == "analytical-fallback"
    assert step.estimated_runtime_seconds == pytest.approx(1.04)
    assert plan.cost.runtime_prediction_source == "analytical-fallback"


def test_unknown_layout_never_claims_a_calibrated_match() -> None:
    plan = plan_symbolic_contractions(
        _matrix_graph(explicit_layout=False),
        SymbolicPlannerOptions(precision_bytes=8, device_profile=_calibrated_profile()),
    )
    assert plan.steps[0].calibration_record_id is None
    assert plan.steps[0].runtime_prediction_source == "analytical-fallback"


def test_calibrated_profile_survives_compiled_plan_serialization() -> None:
    plan = plan_symbolic_contractions(
        _matrix_graph(),
        SymbolicPlannerOptions(precision_bytes=8, device_profile=_calibrated_profile()),
    )
    artifact = CompiledPlanArtifact.from_plan(
        plan,
        selected_backend="torch",
        backend_selection_reason="synthetic calibrated profile test",
        software_metadata={"python": "test", "tensorcontract": "test"},
    )

    restored = CompiledPlanArtifact.from_json(artifact.to_json())
    assert isinstance(restored.plan.device_profile, DeviceCalibrationProfile)
    assert restored.plan.device_profile.stable_hash == _calibrated_profile().stable_hash
    assert restored.stable_hash == artifact.stable_hash


def test_tampered_device_profile_is_rejected() -> None:
    value = _calibrated_profile().to_dict()
    value["gpu_name"] = "Changed GPU"
    with pytest.raises(DeviceProfileError, match="hash does not match"):
        DeviceCalibrationProfile.from_dict(value)
