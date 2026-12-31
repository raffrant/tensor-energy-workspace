from tensorcontract.joint import candidates
from tensorcontract.twin import describe
from tensorcontract import TensorNetwork, TensorNode, Index


def test_static_schedule_features():
    model = dict(schema="cache-model-v1", l2_bytes=16384,
                 curves={"repeat": dict(center_l2=1.1,width_l2=.05)})
    net = TensorNetwork(open_indices=("m","n"))
    for name,size in zip("mkln",(131,17,13,15)):
        net.add_index(Index(name,size))
    for k,ids in zip("ABC",("mk","kl","ln")):
        net.add_node(TensorNode(k,tuple(ids)))
    configs = list(candidates(net,model,[24]))
    rows = [describe(c,model["l2_bytes"]) for c in configs]
    assert all(r["graph"]==[[[0,1],[1,2],[2,3]],[0,3]] for r in rows)
    assert {r["flops"] for r in rows}=={2*(131*17*13+131*13*15),2*(17*13*15+131*17*15)}
    assert all((r["cast_bytes"]>0)==(r["precision"]=="fp16") for r in rows)
    assert any(r["steps"][0]["repeat"]==1 and r["steps"][1]["repeat"]>1 for r in rows)
    assert all(s["working_l2"]>0 for r in rows for s in r["steps"])
