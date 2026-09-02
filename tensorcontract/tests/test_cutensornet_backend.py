"""CPU-only contract tests for the optional cuTensorNet adapter."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tensorcontract.backends import BackendUnavailableError, ExecutionTrace
from tensorcontract.backends.cutensornet import CuTensorNetBackend
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    ReductionNode,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
)
from tensorcontract.symbolics.errors import SymbolicValidationError


def _graph() -> SymbolicGraph:
    graph = SymbolicGraph()
    graph.add_index(SymbolicIndex("i", 2))
    graph.add_index(SymbolicIndex("k", 3, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("j", 4, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("l", 2))
    graph.add_tensor(SymbolicTensor("A", ("i", "k"), (2, 3)))
    graph.add_tensor(SymbolicTensor("B", ("k", "j"), (3, 4)))
    graph.add_tensor(SymbolicTensor("C", ("j", "l"), (4, 2)))
    graph.add_operation(ContractionNode("result", ("A", "B", "C"), ("i", "l")))
    return graph


def _fake_api() -> SimpleNamespace:
    def contract(*arguments, options, optimize, return_info):
        assert options["device_id"] == 0
        assert return_info is True
        operands = arguments[:-1]
        output_indices = tuple(arguments[-1])
        arrays = operands[0::2]
        signatures = tuple(tuple(item) for item in operands[1::2])
        names = tuple(dict.fromkeys(index for signature in signatures for index in signature))
        labels = {name: position for position, name in enumerate(names)}
        einsum_arguments: list[object] = []
        for array, signature in zip(arrays, signatures):
            einsum_arguments.extend((array, [labels[index] for index in signature]))
        einsum_arguments.append([labels[index] for index in output_indices])
        value = np.einsum(*einsum_arguments, optimize=False)
        info = SimpleNamespace(
            path=((0, 1), (0, 1)),
            slices=(("k", 1),),
            num_slices=3,
            largest_intermediate=8.0,
            opt_cost=96.0,
        )
        return value, info

    return SimpleNamespace(contract=contract)


def test_adapter_executes_contraction_and_preserves_optimizer_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tensorcontract.backends.cutensornet as adapter

    monkeypatch.setattr(adapter, "import_module", lambda name: _fake_api())
    backend = CuTensorNetBackend(memory_limit="256 MiB")
    graph = _graph()
    rng = np.random.default_rng(1601)
    bindings = {
        "A": rng.normal(size=(2, 3)),
        "B": rng.normal(size=(3, 4)),
        "C": rng.normal(size=(4, 2)),
    }
    trace = ExecutionTrace.start(backend.name)
    actual = backend.execute(graph, bindings, trace=trace)
    expected = np.einsum("ik,kj,jl->il", bindings["A"], bindings["B"], bindings["C"])

    assert np.allclose(actual, expected)
    report = backend.optimizer_reports["result"]
    assert report.path == ((0, 1), (0, 1))
    assert report.slices == (("k", 1),)
    assert report.num_slices == 3
    assert report.workspace_limit == "256 MiB"
    operation = next(event for event in trace.events if event.kind == "operation")
    assert operation.backend == "cutensornet"
    assert operation.device == "cuda:0"
    assert operation.metadata["optimizer"]["num_slices"] == 3
    assert trace.metadata["cutensornet_memory_limit"] == "256 MiB"
    assert trace.metadata["cutensornet_workspace_bytes"] is None


def test_adapter_import_failure_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    import tensorcontract.backends.cutensornet as adapter

    def unavailable(name: str):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(adapter, "import_module", unavailable)
    with pytest.raises(BackendUnavailableError, match=r"install.*cutensornet.*nvidia-smi"):
        CuTensorNetBackend()


def test_adapter_rejects_non_contraction_nodes_before_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tensorcontract.backends.cutensornet as adapter

    monkeypatch.setattr(adapter, "import_module", lambda name: _fake_api())
    graph = SymbolicGraph()
    graph.add_index(SymbolicIndex("i", 2))
    graph.add_tensor(SymbolicTensor("A", ("i",), (2,)))
    graph.add_operation(ReductionNode("result", "A", ("i",), ()))
    with pytest.raises(SymbolicValidationError, match="ContractionNode only"):
        CuTensorNetBackend().execute(graph, {"A": np.ones(2)})
