# TensorContract capability inventory

This inventory describes the repository at commit
`ffd288b37ff4f3c16d93695943f4b51c725edb81`. Status labels mean
**implemented** (usable for its documented scope), **partial** (present but not
yet broad enough for the project direction), **narrow** (a working special
case), or **absent**. Installed optional packages are not treated as evidence
that a GPU path executed.

## Real entry points

### Primary user-facing API

The root `tensorcontract` package is the primary public API. Its exported
construction and planning surface is `TensorNetwork`, `TensorNode`, `Index`,
`TensorKind`, `RewriteEngine`, `PlanConstraints`, `HardwareProfile`, and
`plan_contraction`, as declared in `src/tensorcontract/__init__.py`.

Execution and the newer operation-graph API are deliberately in additional
namespaces:

- `tensorcontract.backends.get_backend` selects `NumPyBackend` or lazily loads
  the optional `TorchBackend` and `TritonBackend` implementations;
- `tensorcontract.symbolics.SymbolicGraph` represents executable symbolic
  operations, and `plan_symbolic_contractions` produces a pairwise
  `SymbolicExecutionPlan`;
- `tensorcontract.qec.decode_repetition` and
  `tensorcontract.quantum.run_monte_carlo` expose the current QEC application
  paths;
- `tensorcontract.quantum.discovery` is an optional, Qiskit-dependent circuit
  discovery subsystem and is not re-exported by `tensorcontract.quantum`.

### Simplest end-to-end example

From the repository root, the smallest documented vertical slice is:

```bash
PYTHONPATH=src python3 examples/repetition_decode.py
```

It creates `RepetitionCode(3)` and `IndependentPauliNoise.bit_flip(0.1)`, calls
`decode_repetition`, and prints contracted and exhaustively enumerated sector
probabilities, verification status, rewrite traces, candidate plans, the
selected plan, and batch metrics.

### Current input-to-result and input-to-plan paths

The working concrete QEC path is:

```text
RepetitionCode + noise + syndrome
  -> build_repetition_decoding_network() -> TensorNetwork
  -> RewriteEngine.simplify()            -> simplified TensorNetwork + trace
  -> plan_contraction()                   -> PlanningResult.selected
  -> execute_numpy()                      -> sector probability
  -> exhaustive_coset_probabilities()    -> verified DecodeResult
```

`decode_repetition` runs this path once for each logical sector. The concrete
planner creates three greedy `ContractionPlan` candidates (`flops`, `memory`,
and `balanced`) and returns all three plus the selected plan.

The separate symbolic execution path used by the reusable backend interface
is:

```text
SymbolicGraph + runtime bindings
  -> plan_symbolic_contractions() -> SymbolicExecutionPlan.graph
  -> get_backend(name)             -> ExecutionBackend
  -> backend.execute()             -> NumPy array or PyTorch tensor
```

Planning validates the graph, lowers multi-input contractions into pairwise
`ContractionNode` operations, calculates `SymbolicPlanCost`, and returns a
plan. Execution is still eager and consumes the lowered graph; there is no
compiled plan executor or automatic backend scheduler.

### Current GPU path

Two optional GPU routes exist:

1. `get_backend("torch", device="cuda")` executes a `SymbolicGraph` with eager
   PyTorch CUDA operations. `get_backend("triton", device="cuda",
   policy="triton")` can replace only a recognized contiguous FP16/FP32
   rank-three batched matrix multiplication with the custom Triton kernel.
2. `run_monte_carlo(..., backend="gpu")` selects eager PyTorch CUDA for the
   three-qubit trajectory workload. With `fusion_options={"enabled": True}` it
   requests the narrow fused Triton QEC kernel; construction or availability
   failures use the documented fallback path.

Package detection through `available_backends(include_optional=True)` does not
prove that CUDA is usable. The recorded baseline environment could import
PyTorch and Triton but could not access a CUDA device, so it contains no GPU
performance result.

### Reproducible commands

The current CPU batched-matrix-lowering benchmark documented in the README is:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src python3 benchmarks/benchmark_batched_matmul.py
```

The optional GPU comparison, which reports unavailability rather than
inventing a GPU measurement, is:

```bash
PYTHONPATH=src python3 benchmarks/benchmark_three_qubit_gpu.py
```

The current core test command is:

```bash
PYTHONPATH=src python3 -m pytest
```

CI installs `.[test]` and runs `python -m pytest` on Python 3.10, 3.11, and
3.12. Its separate optional discovery job installs
`.[test,quantum-benchmark]` and runs:

```bash
python3 -m pytest tests/quantum/discovery
```

| Area | Existing implementation | Relevant files | Tests | Status | Next limitation |
| --- | --- | --- | --- | --- | --- |
| Tensor-network representation | `TensorNetwork`, `TensorNode`, `Index`, and `TensorKind` provide a concrete named-index network with validation and hyperedge inspection. `SymbolicGraph` separately represents contractions, transposes, elementwise operations, and reductions using `SymbolicTensor` and typed operation nodes. | `src/tensorcontract/ir.py`; `src/tensorcontract/symbolics/ir.py`; `src/tensorcontract/symbolics/model.py` | `tests/test_ir_backend_regressions.py`; `tests/test_symbolic_ir.py`; `tests/test_symbolic_model.py` | Implemented (two separate IRs) | The concrete and symbolic IRs have no single lowering or interoperability contract; neither models placement, memory spaces, or distributed tensors. |
| Circuit or quantum-program input | Optional Qiskit circuits are accepted by `PauliExpectationTask`, `TrialStatePreparationTask`, `analyze_clifford_t_resources`, and the block-based `AlgorithmGenome`. `DominantDeterminantInitializer.initialize_from_mps` creates a minimal determinant-reference genome from array-like MPS cores. | `src/tensorcontract/quantum/discovery/tasks.py`; `src/tensorcontract/quantum/discovery/resources.py`; `src/tensorcontract/quantum/discovery/genome.py`; `src/tensorcontract/quantum/discovery/tensor_initializer.py` | `tests/quantum/discovery/test_stage10.py` | Partial, optional | Input is Qiskit-specific and independent of the tensor execution IR; there is no general quantum-program importer or exact generic MPS-to-circuit compiler. |
| Contraction-path generation | `plan_contraction` builds deterministic greedy `flops`, `memory`, and `balanced` candidates for `TensorNetwork`. `plan_symbolic_contractions` lowers multi-input contractions pairwise with `greedy` or `input-order` selection and explicit fallback metadata. | `src/tensorcontract/planner.py`; `src/tensorcontract/symbolics/planner.py` | `tests/test_planner.py`; `tests/test_planner_regressions.py`; `tests/test_symbolic_planner.py` | Partial | Search is greedy, not beam/global/architecture-aware; `PlanConstraints.beam_width` and `HardwareProfile` do not affect planning. Optional `opt_einsum`/`cotengra` dependencies are not integrated into these planners. |
| Cost estimation | `ContractionStep` records analytic FLOPs, output elements, bytes moved, and arithmetic intensity. `SymbolicPlanCost` records total FLOPs, peak live elements/bytes, and materialization counts using `SymbolicPlannerOptions.precision_bytes`. | `src/tensorcontract/planner.py`; `src/tensorcontract/symbolics/planner.py` | `tests/test_planner.py`; `tests/test_planner_regressions.py`; `tests/test_symbolic_planner.py` | Partial | Estimates are shape-based and are not calibrated against kernel time, bandwidth, transfers, launch overhead, or `HardwareProfile`. |
| Slicing | `build_correlated_noise_tensor_network(..., syndrome_conditioning="slice")` constructs factors for one fixed syndrome; `tensor_fixed_syndrome_probability` exposes that QEC-specific path. | `src/tensorcontract/quantum/tensor_network.py` | `tests/test_three_qubit_tensor_network.py` | Narrow | This is exact problem conditioning, not a general contraction slicer: there is no slice-selection, recombination, or memory-driven slicing planner. |
| Tensor layouts | `TensorBindingSignature` captures runtime shape, dtype, device, strides, layout, storage offset, and autograd state for cache specialization. `recognize_batched_matmul` recognizes only canonical `(B,M,K) x (B,K,N)` lowering; Triton validates contiguous supported inputs. | `src/tensorcontract/symbolics/cache.py`; `src/tensorcontract/backends/lowering.py`; `src/tensorcontract/backends/triton.py` | `tests/test_plan_cache.py`; `tests/test_batched_matmul_lowering.py`; `tests/test_triton_backend.py` | Partial | Layout affects cache identity and narrow dispatch checks, but there is no layout optimizer, transpose/materialization cost selection, or layout propagation pass. |
| Dtype and precision handling | NumPy and PyTorch backends operate on binding dtypes; `TorchBackend` preserves tensor dtype/device unless conversion is requested. Triton batched matmul accepts contiguous CUDA FP16/FP32 inputs. Planner byte cost is configured through `precision_bytes`. | `src/tensorcontract/backends/numpy.py`; `src/tensorcontract/backends/torch.py`; `src/tensorcontract/backends/triton.py`; `src/tensorcontract/symbolics/planner.py` | `tests/test_torch_backend.py`; `tests/test_triton_backend.py`; `tests/test_symbolic_planner.py` | Partial | No accuracy-aware precision policy, mixed-precision propagation, accumulation-error model, or precision selection exists; `precision_bytes` is not inferred from bindings. |
| Execution backends | `execute_numpy` runs concrete plans. The `ExecutionBackend` protocol and lazy registry expose `NumPyBackend`, optional `TorchBackend`, and optional `TritonBackend` for `SymbolicGraph`; unsupported Triton cases fall back explicitly. | `src/tensorcontract/backend.py`; `src/tensorcontract/backends/base.py`; `src/tensorcontract/backends/__init__.py`; `src/tensorcontract/backends/numpy.py`; `src/tensorcontract/backends/torch.py`; `src/tensorcontract/backends/triton.py` | `tests/test_backend_interface.py`; `tests/test_batched_matmul_lowering.py`; `tests/test_torch_backend.py`; `tests/test_triton_backend.py` | Implemented for current scope | General execution is eager; there is no compiled whole-graph backend, backend partitioning, or automatic cross-backend placement. |
| GPU support | `TorchBackend` can execute symbolic operations on CUDA tensors. `TritonBackend` contains a canonical batched-matmul kernel and `_three_qubit_qec_trajectory_kernel`; `run_monte_carlo` supports PyTorch CUDA, requested Triton fusion, and explicit CPU fallback. `is_gpu_available` checks runtime usability. | `src/tensorcontract/backends/torch.py`; `src/tensorcontract/backends/triton.py`; `src/tensorcontract/quantum/monte_carlo.py` | `tests/test_torch_backend.py`; `tests/test_triton_backend.py`; `tests/test_three_qubit_gpu_monte_carlo.py`; `tests/test_three_qubit_fused_gpu.py` | Narrow, optional | Custom kernels cover only two patterns; there is no usable GPU result in the recorded baseline, no GPU CI, occupancy tuning, device capability model, or general GPU contraction engine. |
| Memory management | Planners reject oversized intermediates through `PlanConstraints.max_intermediate_elements`/`max_memory_bytes` and `SymbolicPlannerOptions.max_intermediate_elements`; symbolic liveness estimates peak elements. Monte Carlo `batch_size` bounds sample working sets. | `src/tensorcontract/planner.py`; `src/tensorcontract/symbolics/planner.py`; `src/tensorcontract/quantum/monte_carlo.py` | `tests/test_planner.py`; `tests/test_symbolic_planner.py`; `tests/test_three_qubit_monte_carlo.py` | Partial | There is no runtime allocator, buffer reuse plan, lifetime-driven allocation, spilling, transfer planner, or observed peak-memory enforcement. |
| Scheduling | `ContractionPlan.steps` and `SymbolicExecutionPlan.steps` define deterministic sequential dependency order; each backend interprets graph operations eagerly. | `src/tensorcontract/planner.py`; `src/tensorcontract/symbolics/planner.py`; `src/tensorcontract/backends/numpy.py`; `src/tensorcontract/backends/torch.py` | `tests/test_planner.py`; `tests/test_symbolic_planner.py`; `tests/test_backend_interface.py` | Minimal | No asynchronous GPU scheduler, streams/events, overlap of transfer and compute, kernel concurrency, or multi-device scheduling is present. |
| Profiling | `MonteCarloTimings` separates RNG, host-to-device, kernel, reduction, and device-to-host phases; `MonteCarloResult` also records cache, planning, compilation, execution, and total timing. `TorchExecution` reports optional CUDA peak allocation, while `benchmark_orderings` measures wall time around it. Benchmark scripts record wall-clock measurements. | `src/tensorcontract/quantum/monte_carlo.py`; `src/tensorcontract/symbolics/torch_backend.py`; `src/tensorcontract/symbolics/benchmark.py`; `benchmarks/benchmark_three_qubit_gpu.py`; `benchmarks/benchmark_three_qubit_monte_carlo.py`; `benchmarks/benchmark_triton_batched_matmul.py` | `tests/test_three_qubit_monte_carlo.py`; `tests/test_three_qubit_gpu_monte_carlo.py`; `tests/test_three_qubit_fused_gpu.py` | Partial | No profiler trace integration, per-operation/kernel telemetry, achieved bandwidth/FLOP rate, systematic occupancy measurement, or automated bottleneck attribution exists. |
| Numerical validation | Concrete QEC contractions are compared with `exhaustive_coset_probabilities`; three-qubit tensor contractions compare direct and planned results and check tolerance/non-negativity. Backend tests compare NumPy, PyTorch, and fallback results. Discovery tasks validate exact small-system expectations/fidelities using classical Qiskit simulation. | `src/tensorcontract/qec.py`; `src/tensorcontract/quantum/three_qubit.py`; `src/tensorcontract/quantum/tensor_network.py`; `src/tensorcontract/quantum/discovery/tasks.py` | `tests/test_qec.py`; `tests/test_qec_edge_cases.py`; `tests/test_three_qubit_reference.py`; `tests/test_three_qubit_tensor_network.py`; `tests/test_torch_backend.py`; `tests/quantum/discovery/test_stage10.py` | Implemented for tested small systems | There is no general contraction error budget, conditioning analysis, or cross-precision validation framework for larger programs. |
| Serialization | `AlgorithmGenome.to_json`, `AlgorithmGenome.from_json`, `AlgorithmGenome.canonical_dict`, and `AlgorithmGenome.genome_hash` serialize and identify discovery genomes. `ExecutionPlanCacheKey.digest` and quantum cache keys provide stable in-process lookup identities; plans are copied in process-local LRU caches. Discovery benchmarks write JSON metadata. | `src/tensorcontract/quantum/discovery/genome.py`; `src/tensorcontract/symbolics/cache.py`; `src/tensorcontract/quantum/cache.py`; `src/tensorcontract/quantum/discovery/benchmarks.py` | `tests/test_plan_cache.py`; `tests/test_quantum_plan_cache.py`; `tests/quantum/discovery/test_stage10.py` | Partial | Core/symbolic IRs and execution plans have no versioned persistent format; caches cannot be restored across processes. |
| Benchmarking | Standalone scripts measure batched matmul, plan-cache reuse, exact and Monte Carlo QEC, planned tensor contraction, and optional GPU/Triton paths. `benchmark_orderings` compares symbolic ordering strategies. Discovery `write_benchmark_outputs` emits CSV, optional Parquet, JSON, Markdown, and plots. | `benchmarks/benchmark_batched_matmul.py`; `benchmarks/benchmark_quantum_plan_cache.py`; `benchmarks/benchmark_three_qubit_reference.py`; `benchmarks/benchmark_three_qubit_monte_carlo.py`; `benchmarks/benchmark_three_qubit_tensor_network.py`; `benchmarks/benchmark_three_qubit_gpu.py`; `benchmarks/benchmark_three_qubit_fused_gpu.py`; `benchmarks/benchmark_triton_batched_matmul.py`; `benchmarks/quantum_discovery/run_small_system_benchmarks.py`; `src/tensorcontract/symbolics/benchmark.py`; `src/tensorcontract/quantum/discovery/benchmarks.py` | `tests/quantum/discovery/test_stage10.py` checks discovery artifacts; functional tests cover benchmarked kernels | Implemented as scripts | There is no committed benchmark dataset, standardized machine manifest for all scripts, repeated-statistics policy, CI performance gate, or validated GPU baseline. |
| Examples and documentation | Examples cover repetition decoding, symbolic NumPy execution, optional GPU benchmark display, and QEC plotting. The README, symbolic README, engineering baseline, and fault-tolerant discovery guide document current workflows. | `examples/repetition_decode.py`; `examples/symbolic_numpy_execution.py`; `examples/symbolic_gpu_benchmark.py`; `examples/generate_visualizations.py`; `examples/quantum_qec/plot_correlated_noise.py`; `README.md`; `src/tensorcontract/symbolics/README.md`; `docs/engineering_baseline.md`; `docs/fault_tolerant_algorithm_discovery.md` | `.github/workflows/tests.yml` runs `examples/repetition_decode.py`; example behavior is also covered by subsystem tests | Partial | Documentation is Markdown-only with no generated API reference; most examples are QEC-focused and there is no end-to-end hardware-aware contraction optimization tutorial. |

The smallest evidence-driven next step should be chosen from a measured
baseline rather than inferred from this table. In particular, GPU kernel or
scheduling work should wait until the intended CUDA environment can execute a
representative workload and record per-stage timing and memory data.

## Recommended Stage 02

**Implement a stable, backend-neutral execution trace for symbolic plans.**

This stage directly addresses the audit's profiling gap before changing
planner or kernel behavior. The existing `SymbolicExecutionPlan` already
provides ordered operations and analytic costs, while `NumPyBackend`,
`TorchBackend`, and `TritonBackend` provide a shared execution boundary. An
opt-in trace can therefore join planned estimates to observed execution
without a planner rewrite or vendor-specific profiler dependency.

The implemented Stage 02 API, JSON schema, measurement boundaries, and example
command are documented in `docs/execution_trace.md`. It preserves ordinary
backend return values and adds no asynchronous scheduling, profiler parser,
database, or physical-allocation claim.

## Post-audit Stage 04 update

`src/tensorcontract/planner.py` and
`src/tensorcontract/symbolics/planner.py` now attach a backend-neutral
analytical report to every contraction or lowered operation through their
existing step and plan records. The report adds input/output and temporary
bytes, arithmetic intensity, logical kernel count, peak logical live memory,
transfer and layout traffic where the IR makes them knowable, and an optional
roofline-style runtime signal. Both paths reuse the existing `HardwareProfile`;
the symbolic path requires it explicitly in `SymbolicPlannerOptions` before it
models runtime or transfers.

The formulas, residency assumptions, and limits are documented in
`docs/analytical_cost_model.md`; hand-computable coverage is in
`tests/test_analytical_cost_model.py`. These are planning estimates, not
measured profiler or allocator values. Measured operation durations remain in
the Stage 02 execution trace and the new aggregate estimates are copied into
trace metadata without changing numerical execution.

## Post-audit Stage 05 update

`src/tensorcontract/symbolics/plan_serialization.py` adds the versioned
`CompiledPlanArtifact` around the existing `SymbolicExecutionPlan`. It stores
the complete lowered graph, source-network metadata, operation order, slicing
status, layouts, precision policy, backend decision, analytical costs,
budgets/tolerance, device/software metadata, and a canonical SHA-256 hash.
Plans can be written, loaded, compared, validated, and explained without
execution. The format rejects unsupported metadata and tampered hashes rather
than using unstable object representations. See
`docs/plan_serialization.md` and `tests/test_plan_serialization.py`.

## Post-audit Stage 06 update

`src/tensorcontract/liveness.py` adds deterministic, analysis-only lifetime
reporting for both current plan representations. `analyze_plan_liveness`
records creation and last-use steps, inclusive lifetime intervals, tensor
bytes, estimated logical peak memory, and all capacity-compatible reuse pairs
whose lifetimes provably do not overlap. It does not allocate, reuse, or mutate
buffers. Linear and branching coverage is in `tests/test_liveness.py`; interval
semantics and current allocator/layout limitations are documented in
`docs/liveness_analysis.md`.

## Post-audit Stage 07 update

`PlanConstraints.memory_budget_bytes` now validates the concrete plan's full
logical live working set using Stage 06 analysis. An over-budget plan selects
closed indices deterministically, reports peaks before and after slicing, and
is executed exactly by coordinate slicing plus in-place accumulation in
`src/tensorcontract/backend.py`. `MemoryBudgetError` reports the supported
minimum when no whole-index slicing choice can meet the budget. The policy does
not claim a physical allocator limit and does not mark symbolic plans as
sliced, because the symbolic IR has no executable slice/accumulate operation.
See `docs/memory_budget_slicing.md` and
`tests/test_memory_budget_slicing.py`.

## Post-audit Stage 08 update

`src/tensorcontract/buffers.py` adds a backend-neutral exact-spec buffer pool
for dtype, device, shape, and layout compatible arrays. The symbolic NumPy
backend's opt-in `execute_plan_with_pool` path releases intermediates at Stage
06 last use and writes operations into pooled outputs. Statistics distinguish
logical acquisitions, new allocations, reuse, releases, failures, and byte
counts. The implementation remains synchronous and CPU-only; it adds no CUDA
stream-ordering assumption. See `docs/buffer_pool.md` and
`tests/test_buffer_pool.py`.

## Post-audit Stage 09 update

`src/tensorcontract/device_profile.py` adds versioned, hashed device profiles
with GPU identity, compute capability, CUDA/library versions, dtype,
operation-family shapes/strides, latency, logical bandwidth, and timestamps.
`benchmarks/calibrate_device_profile.py` measures synchronized PyTorch CUDA
matrix contractions when CUDA is usable and otherwise writes explicitly
uncalibrated analytical records. Exact measured matches are labeled
`calibrated`; all shape/dtype/layout mismatches remain
`analytical-fallback`. The Stage 09 environment reported CUDA unavailable, so
no RTX 4060 result is claimed. See `docs/device_profile_calibration.md` and
`tests/test_device_profile.py`.

## Post-audit Stage 10 update

`src/tensorcontract/kernels.py` adds an inspectable kernel candidate contract,
request-level compatibility checks, and deterministic policy selection. The
default registry describes only the existing general NumPy and PyTorch
`einsum` paths. It checks exact dtype and precision policy, layouts, declared
backend availability, device type, memory budget, and deterministic mode, then
returns complete acceptance/rejection reasons. Selection uses explicit backend
preference, workspace, and stable candidate ID; it performs no autotuning.
The specialized Triton path is deliberately not misrepresented as a general
contraction candidate. See `docs/kernel_candidate_registry.md` and
`tests/test_kernel_registry.py`.

## Post-audit Stage 11 update

`src/tensorcontract/autotune.py` adds measured selection for only the canonical
contiguous `bik,bkj->bij` batched-matmul family. Stage 10 policy checks run
before numerical validation, and only candidates within memory, precision,
layout, device, availability, and determinism constraints are measured. The
measurement harness uses warmups, repeated synchronized samples, and median
latency. Results are stored in a versioned JSON cache keyed by device/software
identity, shapes/strides, dtype, equation, effective workspace budget,
precision policy, deterministic setting, and candidate set. Repeated requests
reuse the recorded measurements. The CUDA benchmark reports unavailable in
the current environment rather than producing an analytical or fake timing.
See `docs/measured_autotuning.md`,
`benchmarks/autotune_batched_matmul.py`, and `tests/test_autotune.py`.

## Post-audit Stage 12 update

`src/tensorcontract/layout.py` adds a narrow joint contraction-order and layout
search for `bik,bkj,bjl->bil`. It represents contiguous/strided layouts,
physical index order, shapes, element strides, transpose traffic, and required
output layout. Both legal matrix-chain orders are crossed with preserving an
intermediate, materializing it, changing the next access order through a
strided view, materializing the final permutation, and backend-supported fused
output permutation. The planner reports every candidate and separates
estimated bytes/runtime from measurements. The deterministic benchmark reduced
estimated layout movement from 256 bytes to zero but did not show a measured
speedup for the tiny case. See `docs/layout_aware_planning.md`,
`benchmarks/benchmark_layout_planning.py`, and
`tests/test_layout_planner.py`.

## Post-audit Stage 13 update

`src/tensorcontract/execution_dag.py` lowers a `SymbolicExecutionPlan` or
`CompiledPlanArtifact` into a versioned, serializable operation DAG. It records
contractions, transposes, explicit materialization copies, reductions,
existing elementwise operations, logical allocations/frees, and producer and
consumer dependencies. Validation rejects cycles, missing producer/allocation
edges, use after free, and premature frees. The stable single-stream scheduler
delegates each compute operation to the existing backend through a minimal
one-operation symbolic graph, preserving numerical results. Allocation events
remain logical rather than claims about physical allocator calls. See
`docs/execution_dag.md` and `tests/test_execution_dag.py`.

## Post-audit Stage 14 update

`src/tensorcontract/async_cuda.py` adds a deterministic CPU-inspectable stream
assignment and an optional PyTorch CUDA executor for Stage 13 DAGs. The CUDA
path uses explicit compute/copy streams, records completion events, waits on
all propagated dependency events, and calls `Tensor.record_stream` for
allocator safety. The existing trace records stream IDs, dependency waits,
logical lifetime events, host enqueue durations, and final synchronization.
Unavailable CUDA or incompatible bindings fall back explicitly to the correct
single-stream executor unless disabled. The benchmark contains independent
branches and reports cold/warm comparisons when CUDA works. CUDA was
unavailable in the Stage 14 environment, so no GPU timing is claimed. See
`docs/async_cuda_scheduling.md`,
`benchmarks/benchmark_async_cuda_dag.py`, and
`tests/test_async_cuda.py`.

## Post-audit Stage 15 update

`src/tensorcontract/cuda_graph.py` adds explicit CUDA Graph capture for a
repeated fixed-shape, single-output Stage 13 DAG on one PyTorch CUDA stream.
Capture warms and records the existing single-stream execution, validates
eager and replayed outputs, and exposes graph use through
`CUDAGraphCaptureReport`. Its key includes the serialized DAG hash, shape,
strides, dtype, device, captured addresses, input-address mode, and execution
policy. Replay rejects incompatible bindings or policy changes. The benchmark
separates host launch-submission time from synchronized end-to-end medians and
marks benefit only from the latter. CUDA was unavailable in this environment,
so capture/replay timing remains unmeasured. See
`docs/cuda_graph_capture.md`,
`benchmarks/benchmark_cuda_graph_replay.py`, and
`tests/test_cuda_graph.py`.
