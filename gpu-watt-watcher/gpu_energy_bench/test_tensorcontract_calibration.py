from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from .tensorcontract_calibration import (
    RAW_SCHEMA, RawPlanMeasurement, calibrate, fit_nonnegative_coefficients,
    validate_held_out,
)


def _row(name: str, flops: int, moved: int, steps: int, energy: float | None, *, valid=True):
    return RawPlanMeasurement(
        "calibration", "fixture", name, (("a", "b"),), "torch", "float32",
        flops, moved, 10, steps, 1, 1.0, energy, energy,
        "mock-nvml" if valid else "unavailable", valid, 10 if valid else 0,
        None if valid else "insufficient samples", 0.0, True, True,
    )


def test_nonnegative_fit_recovers_deterministic_coefficients():
    truth = np.asarray((2e-3, 3e-3, 5e-2))
    features = ((2, 7, 1), (5, 3, 2), (11, 13, 3), (17, 2, 4))
    rows = [_row(str(i), *feature, float(np.dot(truth, feature))) for i, feature in enumerate(features)]
    fitted, quality = fit_nonnegative_coefficients(rows)
    assert fitted == pytest.approx(truth)
    assert np.all(fitted >= 0)
    assert quality["training_samples"] == 4


def test_malformed_or_unavailable_measurements_are_not_fitted():
    with pytest.raises(ValueError, match="three valid"):
        fit_nonnegative_coefficients([
            _row("zero", 1, 1, 1, None, valid=False),
            _row("missing", 2, 2, 2, None, valid=False),
        ])


def test_synthetic_end_to_end_exports_loadable_profile_and_raw_data(tmp_path: Path):
    profile_path = tmp_path / "energy-v1.json"
    raw_path = tmp_path / "energy-raw-v1.json"
    profile, raw = calibrate(
        output=profile_path, raw_output=raw_path, synthetic=True,
        backend="torch", dtype="float32",
    )
    tc = __import__("tensorcontract.energy_calibration", fromlist=["EnergyProfile"])
    restored = tc.EnergyProfile.read_json(profile_path, backend="torch", dtype="float32")
    assert restored == profile
    assert profile.provenance["synthetic"] is True
    assert profile.measurement_method == "synthetic-fixture"
    assert raw["synthetic"] is True
    assert raw["held_out_validation"]["held_out_samples"] > 0
    assert raw["held_out_validation"]["mean_absolute_error_joules"] > 0
    assert raw["held_out_validation"]["mean_energy_regret"] == pytest.approx(0.0)
    persisted = json.loads(raw_path.read_text())
    assert persisted["schema_name"] == RAW_SCHEMA
    assert {row["split"] for row in persisted["measurements"]} == {"calibration", "held-out"}
    assert all(row["synthetic"] for row in persisted["measurements"])


def test_validation_and_regret(tmp_path):
    from .tensorcontract_calibration import check_output
    ref = np.array([1000.0])
    assert check_output(ref + 0.0008, ref, "float32")[2]
    for value in (np.nan, np.inf, 1001.0):
        assert not check_output([value], ref, "float32")[2]
    rows = [_row("a", 1, 1, 1, 3), _row("b", 2, 1, 1, 2)]
    assert validate_held_out(rows, np.array([1, 0, 0]))["mean_energy_regret"] == 0.5
    _, raw = calibrate(output=tmp_path/"p", raw_output=tmp_path/"r", synthetic=True, expanded=True)
    assert len({r["workload"] for r in raw["measurements"]}) == 32
    assert all(r["correctness_valid"] for r in raw["measurements"])


def test_controlled_order_selection():
    from .tune_orders import select
    rounds = [dict(default=1, **{"repeat-default": 1.01, "alternative": 0.8}) for _ in range(3)]
    assert select(rounds)["chosen"] == "alternative"
    rounds[1]["alternative"] = 0.97
    assert select(rounds)["chosen"] == "default"
    rounds[1]["alternative"] = 0.8
    rounds[2]["repeat-default"] = 1.4
    assert select(rounds)["chosen"] == "default"
    with pytest.raises(ValueError):
        select(rounds[:2])


def test_plan_search_is_distinct_and_has_one_default_and_one_choice(tmp_path):
    _, raw = calibrate(output=tmp_path/"p", raw_output=tmp_path/"r", synthetic=True)
    for name in {r["workload"] for r in raw["measurements"]}:
        rows = [r for r in raw["measurements"] if r["workload"] == name]
        assert len({r["plan_order"] for r in rows}) == len(rows) >= 2
        assert sum(r["planner_selected"] for r in rows) == 1
        assert sum(r["default_selected"] for r in rows) == 1


def test_mixed_meters_are_not_fitted():
    from dataclasses import replace
    rows = [_row(str(i), i, i+1, 1, .2) for i in range(3)]
    rows[-1] = replace(rows[-1], measurement_method="power_sample_integration")
    with pytest.raises(ValueError, match="one measurement method"):
        fit_nonnegative_coefficients(rows)
