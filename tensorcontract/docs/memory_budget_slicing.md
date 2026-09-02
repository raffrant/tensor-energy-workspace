# Memory-budget validation and exact slicing

Stage 07 adds `memory_budget_bytes: int | None` to the existing
`PlanConstraints` API. The policy applies to the concrete `TensorNetwork` and
`ContractionPlan` path, where tensor data and named closed indices are both
available. It does not invent slice semantics for the separate symbolic IR.

## Usage

```python
from tensorcontract.backend import execute_numpy
from tensorcontract.planner import PlanConstraints, plan_contraction

planning = plan_contraction(
    network,
    PlanConstraints(memory_budget_bytes=100, precision_bytes=8),
)
plan = planning.selected

print("before:", plan.estimated_peak_memory_before_slicing)
print("indices:", plan.slicing_indices)
print("after:", plan.estimated_peak_memory_after_slicing)
print(plan.report())

result = execute_numpy(network, plan)
```

`memory_budget_bytes=None` preserves the previous planning and execution path.
The older `max_memory_bytes` option remains a per-intermediate-output limit;
the new policy validates the complete estimated logical live working set.

## Policy

The planner obtains the unsliced peak from the Stage 06 liveness analysis. If
that peak exceeds the budget, it considers only closed indices with dimension
greater than one. Open indices are never sum-sliced because that would change
the result shape.

Candidate closed indices are selected deterministically. At each iteration,
the policy chooses the remaining index giving the lowest estimated peak, with
the index name as the tie-breaker. Sliced dimensions have logical extent one
within each slice. Selection stops once the budget is met.

The reported after-slicing peak includes:

- all per-slice logical input and intermediate tensors;
- allocate-before-release overlap at each contraction;
- one retained output accumulator when more than one slice is required.

The NumPy executor fixes every selected closed index to one coordinate, runs
the unchanged contraction order, and adds all coordinate results in place.
For a closed index `k`, this is the exact identity

```text
contract(all k) = sum_k contract(k fixed to one coordinate)
```

and therefore preserves the original tensor contraction up to ordinary
floating-point summation order.

## Rejection and limits

If slicing every eligible closed index still exceeds the budget,
`MemoryBudgetError` reports:

- the requested budget;
- the peak before slicing;
- the smallest peak supported by this whole-index coordinate policy;
- the eligible indices considered.

This is logical working-set validation, not a physical allocator guarantee.
The current NumPy reference executor still receives the caller-owned full
input arrays; their external storage, Python/NumPy overhead, alignment, library
workspace, and allocator fragmentation are not included. The policy also does
not implement chunk-size optimization, open-index partitioning, asynchronous
execution, recomputation-versus-storage decisions, or buffer reuse. Those
limitations are reported rather than hidden.

The separate `SymbolicExecutionPlan` currently lacks executable slice nodes
and accumulation semantics. It is intentionally not labeled memory-compliant
through metadata alone; use the concrete path for exact Stage 07 slicing.
