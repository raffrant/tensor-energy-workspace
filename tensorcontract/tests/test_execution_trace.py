"""Tests for stable execution traces and the real NumPy execution path."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tensorcontract.backends import (
    ExecutionTrace,
    ExecutionTraceEvent,
    NumericalValidationRecord,
    TensorTraceRecord,
    execute_with_trace,
)
from tensorcontract.symbolics import (
    ContractionNode,
    IndexRole,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    plan_symbolic_contractions,
)


def test_execution_trace_json_round_trip_is_stable(tmp_path: Path) -> None:
    tensor = TensorTraceRecord(
        name="result",
        shape=(2, 4),
        indices=("row", "column"),
        dtype="float64",
        device="cpu",
        estimated_bytes=64,
    )
    event = ExecutionTraceEvent(
        sequence=0,
        kind="operation",
        name="result",
        operation_type="ContractionNode",
        backend="numpy",
        device="cpu",
        dtype="float64",
        start_time_ns=100,
        end_time_ns=125,
        duration_ns=24,
        output=tensor,
        estimated_flops=24,
        estimated_bytes_read=144,
        estimated_bytes_written=64,
        metadata={"implementation": "einsum"},
    )
    validation = NumericalValidationRecord(
        reference="numpy.einsum",
        passed=True,
        relative_error=0.0,
        maximum_absolute_error=0.0,
        relative_tolerance=1e-7,
        absolute_tolerance=1e-12,
    )
    trace = ExecutionTrace(
        backend="numpy",
        start_time_ns=90,
        end_time_ns=130,
        events=[event],
        validation=validation,
        metadata={"plan_strategy": "greedy", "dimensions": [2, 3, 4]},
    )

    payload = trace.to_json()
    restored = ExecutionTrace.from_json(payload)
    assert restored == trace
    assert restored.to_json() == payload
    assert json.loads(payload)["schema_version"] == 1

    output = trace.write_json(tmp_path / "trace.json")
    assert ExecutionTrace.read_json(output) == trace

    invalid = json.loads(payload)
    invalid["schema_version"] = 2
    with pytest.raises(ValueError, match="unsupported trace schema version"):
        ExecutionTrace.from_json(json.dumps(invalid))


def test_symbolic_example_emits_real_trace_without_changing_result(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "symbolic-trace.json"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(root / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "examples" / "symbolic_numpy_execution.py"),
            "--trace",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert "matches NumPy reference: True" in completed.stdout
    assert f"execution trace: {output}" in completed.stdout
    trace = ExecutionTrace.read_json(output)
    assert trace.backend == "numpy"
    assert trace.end_time_ns is not None
    assert trace.end_time_ns >= trace.start_time_ns
    assert trace.metadata["plan_strategy"] == "greedy"
    assert trace.metadata["plan_total_flops"] == 24
    assert trace.metadata["plan_total_input_bytes_read"] == 144
    assert trace.metadata["plan_total_output_bytes_written"] == 64
    assert trace.metadata["plan_total_temporary_bytes"] == 0
    assert trace.metadata["plan_arithmetic_intensity"] == pytest.approx(24 / 208)
    assert trace.metadata["plan_kernel_count"] == 1
    assert trace.metadata["plan_total_host_device_transfer_bytes"] is None
    assert trace.metadata["plan_estimated_runtime_seconds"] is None

    operations = [event for event in trace.events if event.kind == "operation"]
    assert len(operations) == 1
    operation = operations[0]
    assert operation.name == "result"
    assert operation.operation_type == "ContractionNode"
    assert operation.backend == "numpy"
    assert operation.device == "cpu"
    assert operation.dtype == "float64"
    assert tuple(tensor.shape for tensor in operation.inputs) == ((2, 3), (3, 4))
    assert tuple(tensor.indices for tensor in operation.inputs) == (
        ("row", "inner"),
        ("inner", "column"),
    )
    assert operation.output is not None
    assert operation.output.shape == (2, 4)
    assert operation.output.indices == ("row", "column")
    assert operation.estimated_flops == 24
    assert operation.estimated_bytes_read == 144
    assert operation.estimated_bytes_written == 64
    assert operation.end_time_ns >= operation.start_time_ns
    assert operation.duration_ns >= 0

    assert any(event.kind == "allocation" for event in trace.events)
    assert any(event.kind == "release" for event in trace.events)
    assert trace.validation is not None
    assert trace.validation.passed
    assert trace.validation.relative_error == 0.0


def test_torch_cpu_uses_the_backend_neutral_trace_schema() -> None:
    torch = pytest.importorskip("torch", reason="PyTorch backend is optional")
    from tensorcontract.backends.torch import TorchBackend

    graph = SymbolicGraph()
    graph.add_index(SymbolicIndex("i", 2, IndexRole.FREE))
    graph.add_index(SymbolicIndex("k", 3, IndexRole.CONTRACTED))
    graph.add_index(SymbolicIndex("j", 2, IndexRole.FREE))
    graph.add_tensor(SymbolicTensor("left", ("i", "k"), (2, 3)))
    graph.add_tensor(SymbolicTensor("right", ("k", "j"), (3, 2)))
    graph.add_operation(
        ContractionNode("result", ("left", "right"), ("i", "j"))
    )
    plan = plan_symbolic_contractions(graph)
    left = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    right = torch.arange(6, dtype=torch.float64).reshape(3, 2)
    reference = np.asarray(left.numpy() @ right.numpy())

    execution = execute_with_trace(
        TorchBackend(device="cpu"),
        plan,
        {"left": left, "right": right},
        reference=reference,
    )

    assert np.array_equal(execution.value.numpy(), reference)
    assert execution.trace.backend == "torch"
    operation = next(
        event for event in execution.trace.events if event.kind == "operation"
    )
    assert operation.device == "cpu"
    assert operation.dtype == "torch.float64"
    assert operation.estimated_flops == 12
    assert execution.trace.validation is not None
    assert execution.trace.validation.passed
