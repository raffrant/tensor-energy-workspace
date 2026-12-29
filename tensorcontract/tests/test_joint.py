import pytest

from tensorcontract.joint import bind, candidates, workspace_bytes
from tensorcontract import TensorNetwork, Index, TensorNode

torch = pytest.importorskip("torch")
MODEL = dict(schema="cache-model-v1", l2_bytes=16384,
             curves={"repeat": dict(center_l2=1.1, width_l2=.05)})


def build(eq, dims):
    inputs, output = eq.split("->")
    net = TensorNetwork(open_indices=tuple(output))
    for k, n in dims.items():
        net.add_index(Index(k, n))
    xs = {}
    for k, indices in enumerate(inputs.split(",")):
        net.add_node(TensorNode(str(k), tuple(indices)))
        xs[str(k)] = torch.rand(*(dims[i] for i in indices))
    return net, xs


@pytest.mark.parametrize("eq,dims", [
    ("mk,kl,ln->mn", dict(m=131, k=17, l=13, n=15)),
    ("bi,iaj,jck,bk->bac", dict(b=79, i=4, a=2, j=3, c=2, k=4)),
    ("bij,bjk,bkl->bil", dict(b=77, i=5, j=4, k=4, l=3)),
])
def test_joint_lowering(eq, dims):
    net, xs = build(eq, dims)
    space = list(candidates(net, MODEL, [8, 24]))
    assert len({c.schedule.steps for c in space}) >= 2
    assert {c.precision for c in space} == {"fp32", "tf32", "fp16"}
    assert {c.sms for c in space} == {8, 24}
    assert {c.placement for c in space} == {"tile", "stage"}
    assert len({c.schedule.width for c in space}) >= 2
    for candidate in space:
        if candidate.sms != 24:
            continue
        run = bind(candidate, xs)
        xs["0"].mul_(.999)
        out = run()
        assert workspace_bytes(candidate) >= out.numel()*4
        torch.testing.assert_close(out, torch.einsum(eq, *xs.values()), rtol=.003, atol=.001)


def test_workspace_and_bad_bindings():
    net, xs = build("mk,kl,ln->mn", dict(m=131, k=17, l=13, n=15))
    space = list(candidates(net, MODEL, [24]))
    c = next(c for c in space if c.placement == "tile")
    stage = next(p for p in space if p.schedule == c.schedule and p.precision == c.precision and p.placement == "stage")
    assert workspace_bytes(c) < workspace_bytes(stage)
    with pytest.raises(ValueError):
        bind(c, {**xs, "0": xs["0"].double()})


def test_features_capture_plan_changes():
    from tensorcontract.joint import energy_features
    net, _ = build("mk,kl,ln->mn", dict(m=131, k=17, l=13, n=15))
    space = list(candidates(net, MODEL, [24, 8]))
    rows = [energy_features(c, 24, 16384) for c in space]
    assert {r["sm_fraction"] for r in rows} == {1, 1/3}
    assert all((r["cast_fraction"] > 0) == (c.precision == "fp16")
               for c, r in zip(space, rows))
    assert max(r["log_launches"] for r in rows) > rows[0]["log_launches"]
