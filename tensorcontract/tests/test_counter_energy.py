import math
import pytest
from tensorcontract.counter_energy import estimate_joules, shortlist, verified_choices


def test_portable_rate_and_device_guard():
    model = dict(schema="board-power-ridge-v1", device_architectures={"x": "sm_89"},
                 log_watts=math.log(2), terms=[dict(key="bytes", rate=True, center=0, scale=1, weight=1)])
    args = dict(seconds=0.5, features={"bytes": 1})
    device = dict(gpu_uuid="x", architecture="sm_89")
    assert estimate_joules(model, **args, **device) == pytest.approx(3)
    with pytest.raises(ValueError):
        estimate_joules(model, **args, gpu_uuid="y", architecture="sm_89")
    with pytest.raises(ValueError):
        estimate_joules(model, **device, seconds=1, features={})
    assert shortlist(model, {"base": {}, "a": args, "b": dict(args, seconds=.1)},
                     baseline="base", count=2, **device) == ["base", "b"]


def test_break_even_and_limits():
    alt = dict(pairs=3, saved_j_per_call=2., max_error=.01, worst_ms=3., peak_bytes=1024)
    report = dict(decisions=[dict(clean_controls=3, noise=.01, alternatives=[alt])])
    assert verified_choices(report, calls=3, setup_j=4)[0]["first_profitable_call"] == 3
    for limit in (dict(max_ms=2), dict(tolerance=.001), dict(max_bytes=1000), dict(setup_j=2)):
        assert verified_choices(report, **limit) == []


def test_filter_devices_and_power_states():
    alt = dict(pairs=3, saved_j_per_call=.1, max_error=.001, worst_ms=1, peak_bytes=20)
    case = dict(clean_controls=3, noise=.01, alternatives=[alt], gpu_uuid="a",
                mixed_states=True, power_states=["power_capped", "unconstrained"])
    report = dict(decisions=[case])
    assert not verified_choices(report, stable_only=True)
    assert not verified_choices(report, gpu_uuid="b")
    assert verified_choices(report, gpu_uuid="a")


def test_matched_alternative_survives_unrelated_power_state_change():
    common = dict(pairs=3, max_error=.001, worst_ms=1, peak_bytes=None)
    case = dict(clean_controls=3, noise=.01, mixed_states=True,
                power_states=["power_capped", "unconstrained"],
                alternatives=[dict(common, variant="fp16-8", matched_state=True, saved_j_per_call=.1),
                              dict(common, variant="tf32-24", matched_state=False, saved_j_per_call=.2)])
    assert verified_choices({"decisions": [case]}, stable_only=True)[0]["variant"] == "fp16-8"
    assert verified_choices({"decisions": [case]})[0]["variant"] == "tf32-24"


@pytest.mark.parametrize("bad", [{"max_error": float("nan")}, {"worst_ms": float("inf")},
                                 {"peak_bytes": -1}, {"pairs": 4}])
def test_malformed_evidence_does_not_bypass_budgets(bad):
    alt = dict(pairs=3, saved_j_per_call=2., max_error=.01, worst_ms=3., peak_bytes=1024)
    report = dict(decisions=[dict(clean_controls=3, noise=.01, alternatives=[{**alt, **bad}])])
    assert verified_choices(report, max_ms=4., max_bytes=2048, tolerance=.02) == []
