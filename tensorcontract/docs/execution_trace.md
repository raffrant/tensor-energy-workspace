# Stable execution traces

TensorContract can execute a planned `SymbolicGraph` and emit a readable,
backend-neutral JSON trace without changing the numerical return value. The
trace is an opt-in measurement path; ordinary `ExecutionBackend.execute` calls
retain their existing behavior and return type.

## Usage

The existing symbolic NumPy example can save a trace directly:

```bash
PYTHONPATH=src python3 examples/symbolic_numpy_execution.py \
  --trace symbolic-trace.json
```

The programmatic API accepts an existing `SymbolicExecutionPlan`:

```python
from tensorcontract.backends import NumPyBackend, execute_with_trace
from tensorcontract.symbolics import plan_symbolic_contractions

plan = plan_symbolic_contractions(graph)
execution = execute_with_trace(
    NumPyBackend(),
    plan,
    bindings,
    reference=trusted_result,
    reference_name="numpy.einsum reference",
)
result = execution.value
execution.trace.write_json("execution-trace.json")
```

`result` is the backend's original array or tensor. `execution.trace` is an
`ExecutionTrace`; `ExecutionTrace.read_json` and `from_json` validate and load
the stable representation.

## JSON schema

Every document contains `schema_name = "tensorcontract.execution_trace"` and
integer `schema_version = 1`. Unknown schema names or versions are rejected
instead of being interpreted silently. Top-level fields are:

| Field | Meaning |
| --- | --- |
| `backend` | Backend that executed the plan. |
| `start_time_ns`, `end_time_ns` | Unix-epoch nanosecond timestamps bounding the traced run. |
| `metadata` | Plan strategy, fallback flag, total estimated FLOPs, estimated peak bytes, step count, and caller-supplied JSON metadata. |
| `events` | Ordered records with contiguous `sequence` numbers. |
| `validation` | Optional trusted-reference comparison, also represented by a validation event. |

An event has a `kind` of `operation`, `allocation`, `release`,
`synchronization`, or `validation`. Common fields record the backend, device,
dtype, wall-clock start/end timestamps, measured monotonic duration, input
tensor descriptions, output tensor description, and optional metadata.
Operation events also include the operation name and class, index labels,
runtime shapes, plan-estimated FLOPs, and estimated bytes read and written.

Tensor descriptions use only portable fields: name, shape, index labels,
dtype, device, and estimated byte size. JSON is written with sorted keys,
finite numeric values, and no backend-specific profiler payload.

## Measurement boundaries

- Operation duration uses a monotonic clock. Start and end timestamps use the
  Unix epoch for correlation with other records.
- Bytes read and written are tensor-footprint estimates from runtime values;
  they are not measured memory traffic.
- Allocation and release records describe backend-local logical value
  lifetime. Each record sets `physical_allocation_known` or
  `physical_release_known` to `false`; it does not claim allocator activity or
  physical memory reclamation.
- NumPy records CPU operations directly. PyTorch uses the same schema. During
  an opt-in CUDA trace, PyTorch synchronizes around operations so durations are
  meaningful and records those synchronization events. Normal untraced
  execution remains asynchronous where it was asynchronous before.
- Numerical validation records maximum absolute error, relative L2 error when
  defined, tolerances, reference name, and pass/fail status. It reports rather
  than alters the numerical result.
- Peak memory is not fabricated. The trace carries the planner's analytic
  peak-memory estimate when a plan provides it, but does not label that value
  as a measured allocator peak.
- Stage 04 analytical totals (traffic, temporary bytes, arithmetic intensity,
  logical kernel count, explicit transfer/layout traffic, and optional modeled
  runtime) are stored under `plan_*` metadata keys. They remain estimates;
  event `duration_ns` is the separately measured execution quantity. See
  `docs/analytical_cost_model.md` for formulas and limitations.

The current adapter traces `SymbolicExecutionPlan` execution through the
existing NumPy, PyTorch, and inherited Triton backend interface. It does not
add asynchronous scheduling, Nsight parsing, persistent storage, or a general
event framework.
