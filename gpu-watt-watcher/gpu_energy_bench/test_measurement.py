from __future__ import annotations

from .measurement import measure_execution
from . import nvml_utils
from .registry import TestSpec as RegistryTestSpec, evaluate
from .telemetry import TelemetrySample


class FakeSampler:
    samples_to_return = []

    def __init__(self, index=0, interval_s=0.1):
        self.index = index
        self.interval_s = interval_s
        self.samples = []

    def start(self):
        self.samples = list(self.samples_to_return)

    def stop(self):
        return self.samples

    def integrated_energy_joules(self):
        if len(self.samples) < 2:
            return None
        total = 0.0
        for first, second in zip(self.samples, self.samples[1:]):
            total += 0.5 * (first.power_w + second.power_w) * (second.t - first.t)
        return total if total > 0 else None


def sample(t, power):
    return TelemetrySample(t, power, 0, 0, 0, 0, 0)


def test_total_energy_counter_is_primary_with_direct_sync_boundaries():
    FakeSampler.samples_to_return = [sample(0, 100), sample(1, 100)]
    energies = iter([10.0, 12.5])
    clocks = iter([4.0, 5.0])
    events = []

    measured = measure_execution(
        lambda: events.append("execute") or 42,
        lambda: events.append("sync"),
        sampler_factory=FakeSampler,
        total_energy_reader=lambda _index: next(energies),
        clock=lambda: next(clocks),
    )

    assert events == ["sync", "execute", "sync"]
    assert measured.value == 42
    assert measured.measurement.energy_j == 2.5
    assert measured.measurement.method == "nvml_total_energy"
    assert measured.measurement.valid is True
    assert measured.measurement.duration_s == 1.0
    assert measured.measurement.sample_count == 2
    assert measured.measurement.fallback_reason is None


def test_power_integration_fallback_is_deterministic():
    FakeSampler.samples_to_return = [sample(0, 40), sample(2, 60)]
    clocks = iter([1.0, 3.0])
    measured = measure_execution(
        lambda: None, lambda: None,
        sampler_factory=FakeSampler,
        total_energy_reader=lambda _index: None,
        clock=lambda: next(clocks),
    )
    assert measured.measurement.energy_j == 100.0
    assert measured.measurement.method == "power_sample_integration"
    assert measured.measurement.valid is True
    assert "unsupported" in measured.measurement.fallback_reason


def test_zero_energy_and_insufficient_samples_are_invalid():
    FakeSampler.samples_to_return = [sample(0, 0)]
    clocks = iter([1.0, 2.0])
    energies = iter([7.0, 7.0])
    measured = measure_execution(
        lambda: None, lambda: None,
        sampler_factory=FakeSampler,
        total_energy_reader=lambda _index: next(energies),
        clock=lambda: next(clocks),
    )
    assert measured.measurement.energy_j is None
    assert measured.measurement.method == "unavailable"
    assert measured.measurement.valid is False
    assert "not positive" in measured.measurement.fallback_reason
    assert "fewer than two" in measured.measurement.fallback_reason


def test_warmup_energy_is_excluded_from_steady_state_energy():
    # Simulated NVML counter: allocation/compile/warm-up consume 90 J before
    # measurement begins; only the 7 J steady-state delta may be reported.
    cumulative_j = {"value": 0.0}
    cumulative_j["value"] += 20.0  # prepare/allocation
    cumulative_j["value"] += 30.0  # compilation
    cumulative_j["value"] += 40.0  # warm-up
    FakeSampler.samples_to_return = [sample(0, 50), sample(1, 50)]
    clocks = iter([10.0, 11.0])

    def execute():
        cumulative_j["value"] += 7.0

    measured = measure_execution(
        execute, lambda: None,
        sampler_factory=FakeSampler,
        total_energy_reader=lambda _index: cumulative_j["value"],
        clock=lambda: next(clocks),
    )
    assert cumulative_j["value"] == 97.0
    assert measured.measurement.energy_j == 7.0


def test_nvml_total_energy_conversion_is_mockable(monkeypatch):
    class MockNvml:
        @staticmethod
        def nvmlDeviceGetTotalEnergyConsumption(handle):
            assert handle == "gpu-0"
            return 12_345

    monkeypatch.setattr(nvml_utils, "_NVML_OK", True)
    monkeypatch.setattr(nvml_utils, "pynvml", MockNvml)
    monkeypatch.setattr(nvml_utils, "get_handle", lambda index: f"gpu-{index}")
    assert nvml_utils.total_energy_joules(0) == 12.345


def test_invalid_energy_cannot_pass_an_energy_threshold():
    passed, checks = evaluate(
        RegistryTestSpec("test", "kernel", thresholds={"max_energy_j": 10}),
        {"energy_j": None},
    )
    assert passed is False
    assert len(checks) == 1
    assert checks[0].passed is False


def test_quiet_counter_does_not_poll_or_rerun():
    class Quiet(FakeSampler):
        def start(self):
            raise AssertionError("counter isolation violated")

        def stop(self):
            raise AssertionError("never started")

    for last, valid in ((3., True), (None, False), (float("inf"), False), (0., False)):
        calls = []
        values = iter([1., last])
        stamps = iter([10., 12.])
        result = measure_execution(lambda: calls.append(1), lambda: None,
                                   sampler_factory=Quiet, total_energy_reader=lambda _: next(values),
                                   clock=lambda: next(stamps), isolate_counter=True)
        assert calls == [1]
        assert result.measurement.valid == valid
        assert result.measurement.sample_count == 0


def test_real_sampler_fallback_handles_edges_gaps_and_sparse_windows():
    from .telemetry import TelemetrySampler

    class Recorded(TelemetrySampler):
        def start(self):
            self._t0 = 5.
            self.samples = trace

    def measure():
        stamps = iter([6., 8.])
        return measure_execution(lambda: 1, lambda: None, sampler_factory=Recorded,
                                 total_energy_reader=lambda _: None, clock=lambda: next(stamps),
                                 isolate_counter=True).measurement

    trace = [sample(.98, 900)] + [sample(1.05+i*.1, 50) for i in range(20)] + [sample(3.1, 900)]
    result = measure()
    assert result.valid and result.sample_count == 20
    assert abs(result.energy_j - 100) < 1e-8
    del trace[6:10]
    assert not measure().valid
    trace = trace[:6]
    assert not measure().valid


def test_meter_report_rechecks_saved_power():
    import pytest
    from .meter_report import check_trace

    record = dict(duration_s=2., sample_count=20, energy_j=100.,
                  trace=[(.05+.1*i, 50.) for i in range(20)])
    check_trace(record)
    record["energy_j"] = 99.
    with pytest.raises(ValueError, match="integrated energy"):
        check_trace(record)


def test_cpu_smoke_never_reads_board_and_missing_temperature_fails(monkeypatch):
    import pytest
    pytest.importorskip("torch")
    from . import runner

    def unexpected(*args, **kwargs):
        raise AssertionError("should not read GPU energy for a CPU run")

    monkeypatch.setattr(runner, "measure_execution", unexpected)
    metrics, _ = runner.run("matmul", dict(size=16, repetitions=2), device="cpu")
    assert metrics.energy_j is None and metrics.avg_power_w is None
    assert metrics.max_temp_c is None
    passed, _ = evaluate(RegistryTestSpec("example", "matmul", thresholds={"max_temp_c": 80}),
                         vars(metrics))
    assert not passed


def test_live_runner_uses_sampled_energy_only(monkeypatch):
    from . import runner

    class EndCheck(Exception):
        pass

    def check(execute, sync, **kwargs):
        assert kwargs["total_energy_reader"](0) is None
        raise EndCheck

    def kernel(device, _measure):
        _measure(lambda: None, lambda: None)

    import pytest
    monkeypatch.setattr(runner.kernels, "get", lambda _: kernel)
    monkeypatch.setattr(runner, "measure_execution", check)
    with pytest.raises(EndCheck):
        runner.run("example", {}, device="cuda")
