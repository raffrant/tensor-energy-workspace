# Intermediate liveness analysis

Stage 06 analyzes tensor lifetimes in the existing `ContractionPlan` and
`SymbolicExecutionPlan` representations. It does not allocate storage, mutate
a plan, or execute an operation.

## Usage

The existing symbolic example prints the deterministic report with:

```bash
PYTHONPATH=src python3 examples/symbolic_numpy_execution.py --liveness
```

The API accepts either supported plan type:

```python
from tensorcontract.liveness import analyze_plan_liveness

liveness = analyze_plan_liveness(plan)
print(liveness.report())
print(liveness.estimated_peak_live_memory_bytes)
print(liveness.reuse_opportunities)
```

The report contains one `TensorLifetime` per symbolic input and
operation-created tensor. `report.intermediates` filters the deterministic
sequence to operation-created intermediates and retained outputs.

```text
intermediate   bytes   created_at   last_use   lifetime
------------   -----   ----------   --------   --------
ab                32            0          1   [0, 1]
abc               32            1          2   [1, 2]
result            32            2          3   [2, 3]
```

## Lifetime semantics

Steps are zero-based. Declared input tensors have `created_at = -1`, meaning
they are live before step zero. An operation output is created at its operation
step. `last_use` is the final operation that reads the tensor.

Intervals are inclusive because an input and the output being created from it
must coexist during that operation. A retained plan output has
`last_use = number_of_steps`, representing its lifetime across the plan/output
boundary. Consequently, a buffer is never considered reusable by an output
created in the same step that last reads the old value.

Peak live memory is evaluated immediately after each logical output becomes
live and before dependencies whose final use is that operation become dead.
For a `SymbolicExecutionPlan`, the pass independently recomputes the logical
peak and verifies it equals the Stage 04 cost model. The older concrete
`ContractionPlan` does not retain individual input tensor sizes, so its report
uses the per-step logical peak already computed by that planner while deriving
all intermediate intervals and sizes from its steps.

## Buffer-reuse eligibility

A `BufferReuseOpportunity` is reported only when:

1. the source is a non-retained intermediate;
2. its `last_use` is strictly earlier than the target's `created_at`;
3. its byte capacity is at least the target tensor's byte size.

The output is the complete deterministic set of legal pairs, not a buffer
assignment. It does not account for alignment, backend allocator classes,
device memory spaces, aliasing, views, layout compatibility, asynchronous
kernels, or stream/event ordering. Those constraints must be added before a
future allocation pass may select or apply a reuse opportunity.
