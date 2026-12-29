import pytest

from tensorcontract.cache_partition import Plan, bind, capacity, propose

MODEL = {"schema": "cache-model-v1", "l2_bytes": 32768,
         "curves": {"repeat": {"center_l2": 1.1, "width_l2": .1}}}


@pytest.mark.parametrize("n", [1, 200, 1792, 1793, 4096, 14875])
def test_coverage(n):
    plan = propose(MODEL, n, 8)
    assert plan.active_bytes <= capacity(MODEL)
    spans = list(plan.slices())
    assert len(spans) == plan.tiles
    assert spans[0].start == 0 and spans[-1].stop == n
    assert all(a.stop == b.start for a, b in zip(spans, spans[1:]))
    assert all(0 < s.stop-s.start <= plan.tile for s in spans)


def test_invalid_curve_and_plan():
    with pytest.raises(ValueError):
        propose({**MODEL, "curves": {"repeat": {}}}, 100, 8)
    with pytest.raises(ValueError):
        Plan(10, 0, 3)


@pytest.mark.parametrize("steps", [1, 2, 7, 8])
def test_recurrence_and_mutation(steps):
    torch = pytest.importorskip("torch")
    x, w, b = torch.rand(3, 17, 211).unbind()
    plan = propose(MODEL, x.numel(), steps)
    run = bind(plan, x, w, b)
    for _ in range(2):
        x.add_(.25)
        expected = x
        for _ in range(steps):
            expected = torch.addcmul(b, expected, w)
        actual = run()
        assert actual.shape == x.shape
        torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError):
        bind(plan, x.T, w.T, b.T)
    with pytest.raises(ValueError):
        bind(plan, x, w, b.double())
    with pytest.raises(ValueError):
        bind(plan, x.requires_grad_(), w, b)


def test_plans_share_one_output():
    torch = pytest.importorskip("torch")
    from tensorcontract.cache_partition import bind_options
    xs = torch.rand(3, 32).unbind()
    a, b = Plan(32, 3, 32), Plan(32, 3, 8)
    runs = bind_options([a, b], *xs)
    assert runs[a]() is runs[b]()
    with pytest.raises(ValueError):
        bind_options([a, Plan(32, 2, 32)], *xs)
