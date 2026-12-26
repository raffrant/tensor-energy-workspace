import pytest
from .reference_meter import compare, integrate, read_trace
from .polling_study import orders


def test_clips_boundaries_and_refuses_gaps():
    trace = ([0, 1000000000, 2000000000], [10, 30, 10])
    assert integrate(trace, 500000000, 1500000000, 1000000000) == pytest.approx(25)
    for window in [(-1, 100, 1000000000), (0, 100, 500)]:
        with pytest.raises(ValueError):
            integrate(trace, *window)


def test_wrong_boundary_and_wrong_board(tmp_path):
    p = tmp_path / "trace.csv"
    for device, scope in [("b", "gpu_board"), ("a", "node")]:
        p.write_text(f"utc_ns,watts,gpu_uuid,scope\n1,50,{device},{scope}\n2,50,{device},{scope}\n")
        with pytest.raises(ValueError, match="same GPU"):
            read_trace(p, "a")


def test_bias_and_sync_envelope():
    rows = []
    for i, order in enumerate(orders()):
        for mode in order:
            t = (1+len(rows))*10**9
            rows.append(dict(mode=mode, block=i, start_ns=t, end_ns=t+10**9, seconds=1.,
                             error=0., counter_j=110., sampled_j=None if mode=="isolated" else 101.))
    study = dict(schema="polling-study-v1", scope="gpu_board", gpu_uuid="a", complete=True, rows=rows)
    trace = ([i*10**8 for i in range(181)], [100.]*181)
    def score():
        return compare(study, trace, meter_id="fixture", uncertainty_pct=1., sync_ms=10, max_gap_ms=100)
    result = score()
    assert result["metrics"]["isolated/counter_j"]["median_bias"] == pytest.approx(.1)
    assert sum(r["inside_envelope"] for r in result["comparisons"]) == 12
    rows[0]["seconds"] = 2.
    with pytest.raises(ValueError, match="clock"):
        score()


def test_external_savings_use_call_counts_and_uncertainty():
    rows = [dict(block=0, mode="attention/"+v, start_ns=(i+1)*10**9, end_ns=(i+2)*10**9,
                 sampled_j=100., error=.0002, seconds=1., calls=10 if v == "A" else 20)
            for i, v in enumerate("BAAB")]
    cases = dict(attention={}, chain={}, stencil={})
    rows = [dict(r, mode=name+"/"+r["mode"][-1], block=i%4,
                 start_ns=r["start_ns"]+i*4*10**9, end_ns=r["end_ns"]+i*4*10**9)
            for i, name in enumerate(list(cases)*4) for r in rows]
    study = dict(schema="paired-workloads-v1", gpu_uuid="a", scope="gpu_board", complete=True,
                 machine=dict(gpu_uuid="a"), cases=cases, method="settled-trapezoid-v2", rows=rows)
    trace = ([i*10**8 for i in range(501)], [100.]*501)
    def score():
        return compare(study, trace, meter_id="fixture", uncertainty_pct=10., sync_ms=0, max_gap_ms=100)
    pair = score()["pairs"][0]
    assert pair["observed_floor"] == .5
    assert pair["reference_floor"] == pytest.approx(1-55/90)
    rows.pop()
    with pytest.raises(ValueError, match="incomplete"):
        score()
