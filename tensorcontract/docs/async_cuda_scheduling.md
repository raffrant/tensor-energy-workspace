# Asynchronous single-GPU scheduling

Stage 14 adds an optional PyTorch CUDA scheduler over the Stage 13 execution
DAG. It does not replace the synchronous executor, introduce multiple GPUs, or
use stream priority as a correctness mechanism.

The implementation is in `src/tensorcontract/async_cuda.py`.

## Static schedule

`build_async_schedule` is CPU-safe and deterministic. It assigns:

- contraction, transpose, reduction, and elementwise nodes round-robin across
  explicit compute streams;
- copy nodes to one explicit copy stream when enabled;
- logical allocation and free events to the host.

`AsyncSchedulePlan.independent_operation_pairs` lists executable node pairs for
which neither node is an ancestor of the other. Benchmarks must check
`has_exploitable_parallelism` and refuse workloads without independent work.

## CUDA dependency protocol

`AsyncCUDAScheduler` validates the DAG before execution and then:

1. creates explicit `torch.cuda.Stream` objects on one device;
2. enqueues each operation on its assigned stream;
3. records a CUDA event after every executable node;
4. propagates completion events through host-only allocation/free nodes;
5. calls `stream.wait_event` for dependency events before launching a
   consumer;
6. calls `Tensor.record_stream` for every tensor used on a stream so PyTorch's
   caching allocator cannot reuse storage prematurely;
7. performs one final device synchronization before returning results.

The stream priority passed to PyTorch is only a scheduling hint. All
correctness comes from DAG edges and CUDA event waits.

## Trace

The scheduler emits the existing stable `ExecutionTrace` format. It records:

- logical allocation and release events;
- operation enqueue events and assigned stream IDs;
- every explicit dependency wait as a non-host-blocking synchronization event;
- final device completion synchronization;
- DAG dependencies and fallback metadata.

Operation durations are labeled `host_enqueue_only`. The synchronized
end-to-end wall time is reported separately; enqueue duration is not presented
as kernel duration.

## Fallback

The scheduler uses the Stage 13 single-stream interpreter when:

- PyTorch cannot be imported;
- PyTorch CUDA is unavailable;
- bindings are not PyTorch CUDA tensors;
- bindings span multiple CUDA devices.

`AsyncCUDAExecution.execution_mode` becomes `single-stream-fallback`, and both
the result and trace contain the explicit reason. Set
`AsyncCUDAOptions(allow_fallback=False)` to turn unavailability into an error.

## Cold/warm benchmark

The benchmark contains two dependency-independent matrix contractions and two
materialized transpose copies before a join:

```bash
PYTHONPATH=src python3 benchmarks/benchmark_async_cuda_dag.py \
  --size 1024 \
  --warm-repeats 10 \
  --trace benchmarks/results/async-dag-trace.json
```

It validates asynchronous output against the single-stream CUDA path and
prints cold and warm synchronized wall times for both. It refuses to run if
the DAG has no independent executable nodes.

The Stage 14 development environment reported:

```text
CUDA asynchronous benchmark unavailable: PyTorch CUDA is unavailable
```

Therefore no cold/warm GPU measurements or speedup claim are recorded here.

## Limitations

- The CUDA execution test is skipped when CUDA is unavailable; the actual GPU
  path remains hardware-validation dependent.
- There is one device, one copy stream, and a configurable number of compute
  streams. No multi-GPU behavior is implemented.
- Stream assignment is deterministic round-robin, not performance tuned.
- Physical allocation is still managed by PyTorch; DAG allocation/free events
  remain logical.
- The trace contains host enqueue duration and explicit waits, not profiler
  kernel timestamps.
- Stream construction and trace recording are included in the public async
  execution path and may dominate small workloads.

