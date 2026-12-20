from __future__ import annotations

import json

import pytest

from tensorcontract.energy_calibration import EnergyCalibrationError, EnergyProfile
from tensorcontract.planner import PlanConstraints, plan_contraction
from tensorcontract.qec import IndependentPauliNoise, RepetitionCode, build_repetition_decoding_network
from tensorcontract.rewrite import RewriteEngine


def _profile(**changes) -> EnergyProfile:
    values = dict(
        device_name="Synthetic GPU", device_uuid="GPU-test", backend="torch",
        dtype="float32", measurement_method="synthetic-fixture",
        joules_per_flop=2e-6, joules_per_byte_moved=3e-6,
        joules_per_launch=4e-3,
        calibration_timestamp="2026-09-02T00:00:00+00:00",
        workload="representative tensor contractions",
        provenance={"synthetic": True}, quality={"held_out_mape": 0.1},
    )
    values.update(changes)
    return EnergyProfile(**values)


def _network():
    network, _ = RewriteEngine().simplify(build_repetition_decoding_network(
        RepetitionCode(5), (1, 0, 1, 0), IndependentPauliNoise.bit_flip(0.1), 0,
    ))
    return network


def test_energy_profile_serialization_validation_and_identity(tmp_path):
    profile = _profile()
    restored = EnergyProfile.read_json(
        profile.write_json(tmp_path / "energy.json"), backend="torch", dtype="float32"
    )
    assert restored == profile
    assert len(profile.profile_id) == 16
    assert profile.estimate(flops=10, bytes_moved=20, launches=3) == pytest.approx(
        10 * 2e-6 + 20 * 3e-6 + 3 * 4e-3
    )
    assert profile.to_dict()["coefficients"]["joules_per_flop"] == 2e-6


@pytest.mark.parametrize("field,value", [
    ("joules_per_flop", -1.0), ("joules_per_byte_moved", float("nan")),
    ("joules_per_launch", float("inf")),
])
def test_malformed_coefficients_are_rejected(field, value):
    with pytest.raises(EnergyCalibrationError, match="finite and nonnegative"):
        _profile(**{field: value})


def test_schema_backend_and_dtype_mismatches_are_rejected():
    payload = _profile().to_dict()
    with pytest.raises(EnergyCalibrationError, match="backend"):
        EnergyProfile.from_dict(payload, backend="triton")
    with pytest.raises(EnergyCalibrationError, match="dtype"):
        EnergyProfile.from_dict(payload, dtype="float16")
    payload["schema_version"] = 999
    with pytest.raises(EnergyCalibrationError, match="schema version"):
        EnergyProfile.from_dict(payload)


def test_energy_formula_units_propagate_to_steps_and_plan():
    profile = _profile()
    result = plan_contraction(_network(), PlanConstraints(energy_profile=profile))
    plan = result.selected
    for step in plan.steps:
        assert step.estimated_energy_joules == pytest.approx(profile.estimate(
            flops=step.flops, bytes_moved=step.bytes_moved,
            launches=step.estimated_kernel_count,
        ))
        assert step.energy_profile_id == profile.profile_id
    assert plan.estimated_energy_joules == pytest.approx(
        sum(step.estimated_energy_joules for step in plan.steps)
    )
    assert "estimated_energy_joules=" in plan.report()
    assert " J " in plan.report()
    assert profile.profile_id in plan.report()


def test_energy_objective_selects_minimum_estimated_energy_feasible_plan():
    profile = _profile(joules_per_flop=1e-5, joules_per_byte_moved=1e-3)
    result = plan_contraction(_network(), PlanConstraints(
        energy_objective=True, energy_profile=profile,
        backend="torch", dtype="float32",
    ))
    assert result.selected.estimated_energy_joules == min(
        plan.estimated_energy_joules for plan in result.candidates
    )
    assert result.selected.name in {plan.name for plan in result.candidates}


def test_default_planner_is_exactly_unchanged_without_profile():
    baseline = plan_contraction(_network(), PlanConstraints())
    repeated = plan_contraction(_network(), PlanConstraints())
    assert baseline.selected == repeated.selected
    assert baseline.candidates == repeated.candidates
    assert len(baseline.candidates) == 3
    assert baseline.selected.estimated_energy_joules is None


def test_energy_objective_requires_compatible_profile():
    with pytest.raises(ValueError, match="requires an energy profile"):
        PlanConstraints(energy_objective=True)
    with pytest.raises(ValueError, match="backend"):
        PlanConstraints(energy_objective=True, energy_profile=_profile(), backend="triton")
    with pytest.raises(ValueError, match="dtype"):
        PlanConstraints(energy_objective=True, energy_profile=_profile(), dtype="float16")


def test_beam_finds_cheaper_complete_order_and_executes():
    import numpy as np
    from tensorcontract.ir import Index, TensorNetwork, TensorNode
    from tensorcontract.backend import execute_numpy
    network = TensorNetwork(open_indices=("a", "d"))
    for label, size in zip("abcd", (4, 2, 4, 16)):
        network.add_index(Index(label, size))
    for label in ("ab", "bc", "cd"):
        shape = tuple(network.indices[i].dimension for i in label)
        network.add_node(TensorNode(label, tuple(label), data=np.ones(shape)))
    result = plan_contraction(network, PlanConstraints(
        energy_objective=True, energy_profile=_profile(joules_per_byte_moved=0)))
    assert result.selected.total_flops == 256
    assert result.selected.name.startswith("beam-")
    assert len(result.candidates) == 3
    np.testing.assert_array_equal(execute_numpy(network, result.selected), np.full((4, 16), 8))
