# CUDA Graph capture for repeated workloads

Stage 15 adds an optional CUDA Graph path for one stable workload family: a
fixed Stage 13 execution DAG replayed on a single PyTorch CUDA stream. It does
not capture dynamic shapes, asynchronous multi-stream execution, autograd, or
arbitrary Python control flow.

The implementation is in `src/tensorcontract/cuda_graph.py`.

## Capture contract

`capture_execution_dag` requires:

- one validated execution DAG with one output;
- PyTorch CUDA availability;
- input tensors on one CUDA device;
- fixed shapes, strides, dtypes, and devices;
- no autograd inputs;
- an explicit `CUDAGraphPolicy`.

The function warms the ordinary Stage 13 single-stream path, saves its output
as the eager reference, captures the same path, replays it once, synchronizes,
and validates the replayed output using the configured tolerances. A failed
validation rejects the capture.

`CUDAGraphCaptureReport.capture_used` makes graph use explicit. Its key records:

- a SHA-256 hash of the serialized execution DAG;
- input names, shapes, strides, dtypes, devices, and captured memory addresses;
- captured output shape, dtype, device, strides, and address;
- input-address policy;
- execution policy.

CUDA Graph objects and their addresses are process-local and are not persisted
as reusable JSON artifacts.

## Address policies and invalidation

Two input modes are supported:

- `static-copy` is the default. Capture owns stable internal input buffers.
  Source tensor addresses may change, but shape, stride, dtype, and device must
  still match. Each replay copies source data into the captured buffers.
- `direct` captures the caller's input tensors directly. Their memory addresses
  must remain identical for replay.

`CapturedExecutionDAG.compatibility_reasons` and `replay` detect changes to:

- binding names;
- shape;
- strides;
- dtype;
- device;
- direct-mode memory addresses;
- execution policy.

Any incompatibility raises `CUDAGraphInvalidated`. The captured output storage
is also fixed and is overwritten on every replay; callers must clone an output
that needs to survive later replays.

## Separate measurements

`benchmark_cuda_graph_replay` reports two distinct quantities:

1. Host launch-submission time per call, with device synchronization outside
   each repeated submission loop.
2. Synchronized end-to-end median time, with synchronization after every
   execution.

`CUDAGraphBenchmarkResult.beneficial` is true only when measured graph replay
end-to-end time is lower than measured eager end-to-end time. Reduced host
submission time alone is not labeled an end-to-end benefit.

Run the reproducible fixed-shape benchmark with:

```bash
PYTHONPATH=src python3 benchmarks/benchmark_cuda_graph_replay.py \
  --size 256 \
  --repeats 50 \
  --warmup 3
```

The benchmark uses direct-address mode to isolate replay launch overhead. It
validates the final captured output against eager execution after measurement.

The Stage 15 environment reported:

```text
CUDA Graph benchmark unavailable: PyTorch CUDA is unavailable
```

Therefore CUDA capture, replay, and benefit have not been measured in this
environment, and no CUDA Graph performance gain is claimed.

## Limitations

- The actual capture/replay integration test is skipped without CUDA.
- Capture is single-stream even though Stage 14 provides an asynchronous
  scheduler. Multi-stream graph capture is not implemented.
- There is no persistent CUDA Graph cache across processes.
- Static input staging cost is included in static-copy replay measurements.
- Memory footprint of the CUDA graph-private allocation pool is not yet
  reported.
- Launch-submission timing is a host measurement, not a kernel-duration
  measurement.

