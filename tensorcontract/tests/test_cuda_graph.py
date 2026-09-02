"""CPU-safe capture-contract tests plus optional CUDA replay validation."""

from __future__ import annotations

import numpy as np
import pytest

from tensorcontract.cuda_graph import (
    CUDAGraphBenchmarkResult,
    CUDAGraphCaptureError,
    CUDAGraphCaptureKey,
    CUDAGraphCaptureReport,
    CUDAGraphPolicy,
    CapturedExecutionDAG,
    TensorCaptureSignature,
    capture_execution_dag,
)
from tensorcontract.execution_dag import lower_plan_to_execution_dag
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    plan_symbolic_contractions,
)


class _FakeTensor:
    def __init__(
        self,
        shape=(2, 3),
        strides=(3, 1),
        dtype="torch.float32",
        device="cuda:0",
        address=100,
    ) -> None:
        self.shape = shape
        self._strides = strides
        self.dtype = dtype
        self.device = device
        self._address = address

    def stride(self):
        return self._strides

    def data_ptr(self):
        return self._address


def _simple_dag(size: int = 2):
    graph = SymbolicGraph()
    graph.add_index(SymbolicIndex("i", size, IndexRole.FREE))
    graph.add_index(SymbolicIndex("k", size, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("j", size, IndexRole.FREE))
    graph.add_tensor(SymbolicTensor("A", ("i", "k"), (size, size)))
    graph.add_tensor(SymbolicTensor("B", ("k", "j"), (size, size)))
    graph.add_operation(ContractionNode("result", ("A", "B"), ("i", "j")))
    return lower_plan_to_execution_dag(plan_symbolic_contractions(graph))


def _captured_contract(input_mode: str = "direct") -> CapturedExecutionDAG:
    signature = TensorCaptureSignature(
        "A", (2, 3), (3, 1), "torch.float32", "cuda:0", 100
    )
    output = TensorCaptureSignature(
        "result", (2, 2), (2, 1), "torch.float32", "cuda:0", 300
    )
    key = CUDAGraphCaptureKey(
        "dag-hash", (signature,), output, "single-stream-dag-v1", input_mode
    )
    report = CUDAGraphCaptureReport(
        True, 0.01, True, 0.0, 0.0, key, 3
    )
    return CapturedExecutionDAG(
        dag=_simple_dag(),
        policy=CUDAGraphPolicy(input_mode=input_mode),
        graph=None,
        stream=None,
        static_bindings={"A": _FakeTensor()},
        captured_result=None,  # type: ignore[arg-type]
        report=report,
        torch_runtime=None,
    )


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        (_FakeTensor(shape=(3, 3)), "shape changed"),
        (_FakeTensor(strides=(1, 2)), "strides changed"),
        (_FakeTensor(dtype="torch.float16"), "dtype changed"),
        (_FakeTensor(device="cuda:1"), "device changed"),
        (_FakeTensor(address=200), "memory address changed"),
    ],
)
def test_direct_capture_invalidates_all_required_tensor_changes(
    changed: _FakeTensor, expected: str
) -> None:
    captured = _captured_contract("direct")
    reasons = captured.compatibility_reasons({"A": changed})
    assert any(expected in reason for reason in reasons)


def test_static_copy_uses_internal_addresses_but_still_checks_tensor_spec() -> None:
    captured = _captured_contract("static-copy")

    assert captured.compatibility_reasons({"A": _FakeTensor(address=999)}) == ()
    reasons = captured.compatibility_reasons({"A": _FakeTensor(shape=(3, 3))})
    assert any("shape changed" in reason for reason in reasons)
    assert captured.report.key.input_signatures[0].memory_address == 100


def test_execution_policy_change_invalidates_capture() -> None:
    captured = _captured_contract()
    reasons = captured.compatibility_reasons(
        {"A": _FakeTensor()}, execution_policy="different-policy"
    )
    assert reasons == (
        "execution policy changed from 'single-stream-dag-v1' to 'different-policy'",
    )


def test_benchmark_result_and_report_state_benefit_explicitly() -> None:
    result = CUDAGraphBenchmarkResult(10, 4.0, 1.0, 3.0, 2.0)
    assert result.beneficial
    assert result.launch_submission_ratio == 4.0
    assert result.end_to_end_ratio == 1.5

    captured = _captured_contract()
    assert "beneficial: unknown until benchmarked" in captured.report.explain()
    captured.report.eager_end_to_end_seconds = result.eager_end_to_end_seconds
    captured.report.graph_end_to_end_seconds = result.graph_end_to_end_seconds
    captured.report.beneficial = result.beneficial
    assert "beneficial for measured end-to-end workload: True" in (
        captured.report.explain()
    )


def test_capture_policy_validation() -> None:
    with pytest.raises(ValueError, match="input_mode"):
        CUDAGraphPolicy(input_mode="unsafe")
    with pytest.raises(ValueError, match="warmup_iterations"):
        CUDAGraphPolicy(warmup_iterations=0)
    with pytest.raises(ValueError, match="tolerances"):
        CUDAGraphPolicy(relative_tolerance=-1.0)


def test_cuda_capture_replay_matches_eager_when_available() -> None:
    torch = pytest.importorskip("torch", reason="PyTorch is optional")
    if not torch.cuda.is_available():
        with pytest.raises(CUDAGraphCaptureError, match="CUDA is unavailable"):
            capture_execution_dag(
                _simple_dag(),
                {"A": np.ones((2, 2)), "B": np.ones((2, 2))},
            )
        pytest.skip("CUDA is unavailable")
    from tensorcontract.backends.torch import TorchBackend
    from tensorcontract.execution_dag import execute_execution_dag

    dag = _simple_dag(8)
    generator = torch.Generator(device="cuda").manual_seed(20260819)
    first = torch.randn((8, 8), device="cuda", generator=generator)
    second = torch.randn((8, 8), device="cuda", generator=generator)
    captured = capture_execution_dag(dag, {"A": first, "B": second})
    new_first = torch.randn((8, 8), device="cuda", generator=generator)
    new_second = torch.randn((8, 8), device="cuda", generator=generator)
    expected = execute_execution_dag(
        dag,
        TorchBackend(device="cuda"),
        {"A": new_first, "B": new_second},
    ).output()
    torch.cuda.synchronize()

    actual = captured.replay({"A": new_first, "B": new_second}).output()

    torch.testing.assert_close(actual, expected)
    assert captured.report.validation_passed
    assert captured.report.capture_used
