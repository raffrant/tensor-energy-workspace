import pytest

from tensorcontract import Index, TensorNetwork, TensorNode
from tensorcontract.partition_contraction import bind, plan

torch = pytest.importorskip("torch")


def model(budget):
    return dict(schema="cache-model-v1", l2_bytes=budget,
                curves={"repeat": dict(center_l2=1.2, width_l2=.05)})


def build(equation, dims):
    src, dst = equation.split("->")
    net = TensorNetwork(open_indices=tuple(dst))
    for k, v in dims.items():
        net.add_index(Index(k, v))
    for i, ids in enumerate(src.split(",")):
        net.add_node(TensorNode(str(i), tuple(ids)))
    xs = {k: torch.randn(*(dims[i] for i in node.indices)) for k, node in net.nodes.items()}
    return net, xs


@pytest.mark.parametrize("eq,dims,budget", [
    ("ik,kj->ij", dict(i=93, k=15, j=19), 6000),
    ("ik,kj->ij", dict(i=73, k=15, j=67), 2800),
    ("ik,kj->ji", dict(i=73, k=15, j=67), 2800),
    ("bik,bkj->bij", dict(b=31, i=4, k=5, j=6), 3000),
    ("bi,bij,bjk,bk->b", dict(b=19, i=2, j=4, k=3), 950),
    ("bi,iaj,jck,bk->bac", dict(b=33, i=3, a=2, j=3, c=2, k=4), 1700),
    ("ab,bc,cd->ad", dict(a=17, b=4, c=2, d=3), 360),
    ("ia,ib,ic->abc", dict(i=2, a=23, b=2, c=2), 500),
])
def test_equal_work_and_updates(eq, dims, budget):
    net, xs = build(eq, dims)
    tiled = plan(net, model(budget))
    assert tiled.tiles > 1 and tiled.active_bytes <= budget
    if budget == 2800:
        assert tiled.second_axis is not None
    run = bind(net, tiled, xs)
    for _ in range(2):
        xs["0"].add_(.2)
        ref = torch.einsum(eq, *xs.values())
        torch.testing.assert_close(run(), ref, atol=2e-5, rtol=2e-5)


def test_closed_network_and_invalid_inputs():
    net, xs = build("ik,ki->", dict(i=5, k=6))
    p = plan(net, model(20))
    assert p.tiles == 1
    torch.testing.assert_close(bind(net, p, xs)(), torch.einsum("ik,ki->", *xs.values()))
    with pytest.raises(ValueError):
        bind(net, p, {**xs, "0": xs["0"].requires_grad_()})
    net.scalar = 2.
    with pytest.raises(ValueError):
        plan(net)


def test_invariant_contraction_once_per_call(monkeypatch):
    net, xs = build("ab,bc,cd->ad", dict(a=57, b=4, c=2, d=3))
    p = plan(net, model(512), order=(("1","2"), ("0","_t0")))
    assert p.axis == "a" and p.tiles > 1
    seen = []
    mm = torch.mm

    def track(x, y, **kwargs):
        seen.append(x.shape)
        return mm(x, y, **kwargs)
    monkeypatch.setattr(torch, "mm", track)
    run = bind(net, p, xs)
    for _ in range(2):
        xs["1"].add_(.2)
        torch.testing.assert_close(run(), xs["0"] @ (xs["1"] @ xs["2"]))
    assert seen.count(xs["1"].shape) == 2


def test_shared_destination_and_batch_hyperedge():
    from tensorcontract.partition_contraction import bind_options
    eq = "bi,bij,bjk,bkl,bl->b"
    net, xs = build(eq, dict(b=64, i=4, j=4, k=4, l=4))
    a, b = plan(net), plan(net, model(2500))
    assert b.tiles > 1
    runners = bind_options(net, {a, b}, xs)
    ref = torch.einsum(eq, *xs.values())
    output = runners[a]()
    torch.testing.assert_close(output, ref)
    assert runners[b]() is output
    torch.testing.assert_close(output, ref)


def test_matrix_network():
    from tensorcontract.partition_contraction import matrix_network
    for shape in [(), (5,)]:
        a, b = torch.randn(*shape, 101, 34), torch.randn(*shape, 34, 123)
        net, xs = matrix_network(a, b)
        p = plan(net, model(9000))
        torch.testing.assert_close(bind(net, p, xs)(), a @ b)
    with pytest.raises(ValueError):
        matrix_network(a, b[0])
