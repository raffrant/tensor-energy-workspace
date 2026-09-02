# Reusable intermediate buffer pool

Stage 08 adds a minimal backend-neutral pool interface and integrates it with
the symbolic NumPy backend. The pool follows Stage 06 last-use information; it
does not change contraction order or infer asynchronous lifetimes.

## Demonstration

```bash
PYTHONPATH=src python3 examples/symbolic_numpy_execution.py --buffer-pool
```

For a programmatic symbolic plan:

```python
from tensorcontract.backends.numpy import NumPyBackend

execution = NumPyBackend().execute_plan_with_pool(plan, bindings)
result = execution.value
print(execution.statistics)
print("allocations avoided:", execution.statistics.allocations_avoided)
```

Ordinary `execute` behavior is unchanged. Pooled execution is explicit so its
allocation policy can be measured independently.

## Backend-neutral interface

`src/tensorcontract/buffers.py` defines:

- `BufferSpec`: exact shape, dtype, device, layout, and item size;
- `ReusableBufferPool.acquire`: reuse a released exact-spec buffer or call the
  backend allocator;
- `ReusableBufferPool.release`: make a buffer eligible only after logical last
  use;
- `BufferPoolStatistics`: acquisitions, allocations, reuse, releases,
  failures, live/free counts, and allocated/reused/peak-live bytes;
- `PooledExecution`: the numerical value and immutable statistics snapshot.

Compatibility is deliberately strict. Dtype, device, shape, and layout must
all match. A larger differently shaped allocation is not reshaped in this
stage. Active buffers are never candidates, so overlapping lifetimes cannot
alias.

If no compatible buffer is free, allocation is the safe fallback. If the
backend allocator or validator fails, the exception propagates, the failure is
counted, and no active logical buffer is published. Releasing an unknown or
already released logical name raises `BufferPoolError`.

## NumPy execution

`NumPyBackend.execute_plan_with_pool` obtains deterministic last-use steps from
`analyze_plan_liveness`. Each contraction, transpose, elementwise operation,
or reduction acquires its output before releasing dependencies used for the
last time in that step. This preserves the inclusive lifetime semantics from
Stage 06.

NumPy operations write into pool-provided outputs using `out=` or
`numpy.copyto`. On the tested four-matrix linear chain, three logical output
acquisitions use two allocations and one reuse, with the pooled numerical
result equal to ordinary execution.

## Limits

This stage manages intermediate output arrays only. Input ownership, hidden
NumPy/einsum workspace, alignment classes, views/alias analysis, resizing,
cross-device copies, and the Stage 07 concrete sliced executor are outside the
pool. There is no CUDA dependency, stream-ordered allocation, event tracking,
or asynchronous reuse. A future GPU integration must not release memory until
the producing and consuming streams have completed.
