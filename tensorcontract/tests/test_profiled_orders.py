import json

import numpy as np
import pytest

from tensorcontract.backend import execute_numpy
from tensorcontract.profiled_orders import (PreparedOrder, bind, candidates,
                                             describe, surrogate)


def chain():
    return surrogate(dict(dimensions=dict(i=20, j=3, k=20, l=3),
                          nodes=dict(A="ij", B="jk", C="kl"),
                          open_indices="il", scalar=1.5))


def test_roundtrip_and_memory_limits():
    network = chain()
    baseline = [("A", "B"), ("_t0", "C")]
    plans = candidates(network, baseline=baseline)
    assert min(p.total_flops for p in plans.values()) < plans["baseline"].total_flops
    spec = json.loads(json.dumps(describe(network, plans)))
    assert set(spec) == {"dimensions", "nodes", "open_indices", "scalar", "orders"}
    assert surrogate(spec).open_indices == network.open_indices
    for p in plans.values():
        np.testing.assert_allclose(execute_numpy(network, p), execute_numpy(network, plans["baseline"]),
                                   atol=1e-4)
    with pytest.raises(MemoryError):
        candidates(network, baseline=baseline, max_intermediate_bytes=500)


def test_prepared_snapshots_do_not_alias_arrays():
    torch = pytest.importorskip("torch")
    network = chain()
    plan = candidates(network)["baseline"]
    compiled = PreparedOrder(network.copy(), plan, bind(network, "cpu"), {})
    expected = torch.tensor(execute_numpy(network, plan))
    network.nodes["A"].data[:] = 0
    torch.testing.assert_close(compiled(), expected)
    torch.testing.assert_close(compiled(), expected)


def test_nonfinite_data_rejected():
    network = chain()
    network.nodes["A"].data[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        candidates(network)
