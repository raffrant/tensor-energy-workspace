# TensorContract engineering map and baseline

This document records the implementation as inspected at commit
`ffd288b37ff4f3c16d93695943f4b51c725edb81` on 2026-08-19. It is a
point-in-time engineering map, not a redesign proposal. No planner, backend,
kernel, or runtime behavior was changed while producing it.

## Project boundary

TensorContract currently contains five related but distinct subsystems:

1. A concrete named-index tensor-network IR, deterministic rewrite engine,
   analytic contraction planner, and NumPy executor.
2. A symbolic operation graph with deterministic pairwise lowering, static
   cost estimates, and an in-memory specialization cache.
3. NumPy, PyTorch, and narrowly scoped Triton execution backends for the
   symbolic graph.
4. Exact three-qubit/repetition-code QEC, tensor-network validation, and
   NumPy/PyTorch/Triton Monte Carlo workflows.
5. An optional Qiskit-based fault-tolerant circuit-discovery and resource-
   screening package.

These layers overlap but are not interchangeable. In particular, the legacy
concrete `TensorNetwork` path and the newer `SymbolicGraph` path have separate
planners and executors.

## Repository layout

| Path | Current responsibility |
| --- | --- |
| `src/tensorcontract/ir.py` | Concrete tensor-network indices, tensor nodes, kinds, validation, and hyperedges. |
| `src/tensorcontract/rewrite.py` | Fixed-point scalar folding, identity elimination, and degree-one absorption with traces. |
| `src/tensorcontract/planner.py` | Three deterministic greedy candidate orders and analytic FLOP/storage estimates for the concrete IR. |
| `src/tensorcontract/backend.py` | Compatibility NumPy executor for concrete pairwise plans. |
| `src/tensorcontract/symbolics/` | Symbolic graph IR, pairwise lowering, plan cost/liveness estimates, in-memory plan cache, materialization, and reporting. |
| `src/tensorcontract/backends/` | Execution protocol, lazy backend registry, NumPy/PyTorch interpreters, batched-matmul recognition, and optional Triton kernels. |
| `src/tensorcontract/qec.py` | Concrete-IR repetition-code decoder verified against exhaustive enumeration. |
| `src/tensorcontract/quantum/` | Exact three-qubit model, symbolic tensor networks, Monte Carlo, caching, and visualization/export utilities. |
| `src/tensorcontract/quantum/discovery/` | Optional Qiskit circuit tasks, Clifford+T resources, synthesis, typed genomes, rewrites, search, toy QPE, tensor-informed initialization, and benchmarks. |
| `tests/` | CPU reference, IR, planning, cache, backend, QEC, optional CUDA/Triton, visualization, and discovery tests. |
| `examples/` | Repetition decoding, symbolic NumPy/PyTorch execution, GPU benchmark display, and visualization generation. |
| `benchmarks/` | Standalone microbenchmarks; they are not pytest performance gates. |
| `.github/workflows/tests.yml` | CPU core matrix on Python 3.10--3.12 and a Python 3.11 optional quantum-discovery job. |

The repository also contains local `build/` and `*.egg-info` products that are
ignored. Some historical `__pycache__`/`.pyc` files are already tracked even
though current ignore rules exclude new cache files. They are repository
hygiene debt, not runtime inputs.

## Packaging and dependencies

The project uses the PEP 517 setuptools backend configured only through
`pyproject.toml`; no lock file, tox configuration, or alternative package
manager configuration is present.

Core requirements are Python 3.10+, NumPy 1.23+, and SymPy 1.11+. Optional
extras are:

- `test`: pytest;
- `torch`: PyTorch 2+;
- `triton`: PyTorch 2+ and Triton 3+;
- `planning`: opt_einsum and cotengra;
- `visualization`: Matplotlib;
- `quantum`: Qiskit 1.2 through 2.x;
- `quantum-benchmark`: Qiskit, pandas, PyArrow, and Matplotlib.

Optional runtimes are imported lazily by the backend registry. Importing the
base `tensorcontract` package does not import Qiskit, PyTorch, or Triton.

## Public API map

The root package intentionally exposes eight names:

```text
HardwareProfile, Index, PlanConstraints, RewriteEngine,
TensorKind, TensorNetwork, TensorNode, plan_contraction
```

Additional supported namespaces are:

- `tensorcontract.backends`: backend errors/protocol, `NumPyBackend`, backend
  availability probes, and `get_backend`;
- `tensorcontract.symbolics`: 36 exported graph, operation, planner, cache,
  model, and NumPy execution symbols;
- `tensorcontract.quantum`: 60 exported exact-model, tensor-network,
  Monte Carlo, cache, visualization, and export symbols;
- `tensorcontract.quantum.discovery`: the optional Qiskit discovery API.

The `__all__` declarations in each package are the authoritative detailed
lists. The discovery package is deliberately not re-exported by
`tensorcontract.quantum`, preserving the non-Qiskit base import.

## Current execution paths

### Concrete tensor-network path

```text
TensorNetwork
  -> RewriteEngine.simplify()
  -> plan_contraction()
  -> PlanningResult.selected
  -> execute_numpy()
```

`plan_contraction` constructs three candidates named `flops`, `memory`, and
`balanced`. Each repeatedly chooses one feasible tensor pair greedily. The
selected plan minimizes the configured weighted FLOP/peak-element score, then
uses deterministic tie breaking. `max_intermediate_elements` and
`max_memory_bytes` are enforced per produced intermediate.

Despite the module description, this is not currently a beam search:
`PlanConstraints.beam_width` is stored but unused. `HardwareProfile` fields
(`memory_bytes`, bandwidth, and peak FLOP/s) are also stored but do not
currently influence selection or runtime estimates. `bytes_moved` and
arithmetic intensity are analytic per-step estimates, not profiler readings.

### Symbolic graph path

```text
SymbolicGraph
  -> graph.validate()
  -> plan_symbolic_contractions()
  -> pairwise SymbolicExecutionPlan
  -> ExecutionBackend.execute()
```

Supported symbolic operations are contraction, transpose, elementwise
addition/multiplication, and reduction. The planner supports `greedy` and
`input-order`; an unavailable strategy either lowers through input order with
an explicit fallback record or raises when fallback is disabled. Its cost
model tracks FLOPs, output materialization, peak live elements, and peak bytes
from a fixed `precision_bytes` value.

`InMemoryPlanCache` is a thread-safe process-local LRU. Its key includes graph
structure, runtime shape/dtype/device/layout/strides, autograd state, backend
configuration, and planner options. Stored and returned plans are copied.
There is intentionally no persistent cache format.

### Backend support

| Backend | Current behavior | Important boundary |
| --- | --- | --- |
| NumPy | Correctness interpreter using eager operations; canonical rank-3 batched matmul lowers to `numpy.matmul`, otherwise `einsum(optimize=False)`. | CPU only; no compilation. |
| PyTorch | Eager symbolic interpreter preserving existing device, dtype, and autograd unless conversion is requested. | General contractions use `torch.einsum`; no compilation or fusion. |
| Triton | Subclasses the PyTorch backend and can run one canonical contiguous CUDA FP16/FP32 batched-matmul kernel plus one fused three-qubit trajectory kernel. | Default policy remains PyTorch; unsupported inputs fall back explicitly. CUDA is required for custom kernels. |

`available_backends(include_optional=True)` reports whether packages can be
found, not whether a usable CUDA device exists. Device usability must be
checked separately through backend construction or `is_gpu_available()`.

### Quantum/QEC paths

The concrete repetition decoder constructs one network per logical sector,
applies deterministic rewrites, plans and executes each network, and verifies
the result against exhaustive enumeration.

The newer three-qubit tensor workflow builds a `SymbolicGraph`, creates a
pairwise plan, evaluates both the direct and planned graphs with the NumPy
backend, and rejects differences above tolerance or negative probabilities.

The Monte Carlo workflow supports:

- vectorized, optionally chunked NumPy;
- eager PyTorch CUDA when a usable device exists;
- explicitly requested Triton fusion for aggregate trajectories;
- deterministic fallback to NumPy when CUDA is unavailable;
- backend-plan caching and separate planning, compilation, execution, RNG,
  transfer, reduction, and total timing fields.

### Fault-tolerant discovery path

The optional discovery package is CPU-only classical Qiskit simulation in the
current test suite. It provides task validation, strict Clifford+T accounting,
typed circuit genomes and rewrites, constrained Pareto search, a transparent
fault-tolerance model, toy QPE components, and benchmark artifacts. It is not
a GPU execution backend and makes no quantum-advantage claim.

## Tests and CI

The test suite covers IR validation, rewrites, planners, cache specialization,
NumPy/PyTorch/Triton dispatch and fallback, exact QEC references, Monte Carlo,
visualization, and optional discovery. CUDA tests use explicit skip conditions;
they do not convert absence of hardware into a passing GPU result.

CI currently provides:

- core installation and pytest on Python 3.10, 3.11, and 3.12;
- the repetition-code reference example on each core job;
- a separate Python 3.11 `quantum-benchmark` installation and discovery test;
- a check that the base import remains Qiskit-independent.

There is no GPU CI job and no benchmark regression threshold. The current
baseline commit's public workflow completed successfully:
<https://github.com/raffrant/tensorcontract/actions/runs/32282826806>.

## Reproducible baseline environment

The measurements below were collected on:

```text
OS: WSL2 Linux 6.18.33.2, x86_64
CPU: Intel Core i7-13700H, 20 logical CPUs
RAM: 15 GiB
Python: 3.10.12
NumPy: 1.26.4
SymPy: 1.13.1
PyTorch: 2.4.1+cu121
Triton: 3.0.0
```

`nvidia-smi` failed with `GPU access blocked by the operating system`.
PyTorch reported `cuda_available=False` and zero devices. Consequently, no
current GPU runtime, GPU memory, kernel, occupancy, or speedup result was
recorded. Installed PyTorch/Triton packages alone are not evidence that their
CUDA paths executed.

### Correctness baseline

Core command:

```bash
PYTHONPATH=src /usr/bin/python3 -m pytest -o addopts='' -ra
```

Result: 240 passed, 29 skipped in 7.16 seconds. Skips covered the optional
Qiskit module and unavailable CUDA/Triton execution.

Discovery command, using an environment with Qiskit 2.5.2 and benchmark
dependencies:

```bash
PYTHONPATH=src python -m pytest -o addopts='' -ra tests/quantum/discovery
```

Result: 18 passed in 2.40 seconds.

Both `examples/repetition_decode.py` and
`examples/symbolic_numpy_execution.py` completed. The repetition decoder
matched exhaustive probabilities and verified all four syndromes; the
symbolic result matched its NumPy reference.

### CPU performance observations

All contraction microbenchmarks below fixed OpenBLAS, OpenMP, and MKL thread
counts to one. They are local observations, not portable performance claims.

Canonical batched-matmul lowering:

| Workload | General einsum | Selected path | Ratio | Error |
| --- | ---: | ---: | ---: | ---: |
| tiny `(1,2,2,2)` | 0.0222 ms | 0.0190 ms | 1.17x | 0 |
| small `(4,8,8,8)` | 0.0249 ms | 0.0194 ms | 1.28x | 0 |
| medium `(16,64,64,64)` | 3.0789 ms | 0.5642 ms | 5.46x | 0 |
| large `(8,128,128,128)` | 11.3186 ms | 2.0289 ms | 5.58x | 0 |
| transposed fallback | 0.0245 ms | 0.0256 ms | 0.96x | 0 |

The fallback difference is approximately one microsecond and should not be
treated as a stable regression without repeated process-level measurements.

For the five exact three-qubit tensor-network cases, planned and direct values
agreed exactly. On these tiny graphs the planned eager path was slower:
direct/planned ratios ranged from 0.475x to 0.615x. Planning took 0.868--2.466
ms. This measures interpreter/graph overhead as well as contraction work.

The exact CPU reference measured 14.906 microseconds for the probability
table, 162.156 microseconds for all syndrome decodes, and 332.472 microseconds
for exact diagnostics. Both normalization errors were zero.

At 10,000 Monte Carlo shots, the scalar Python, vectorized NumPy, and chunked
NumPy implementations produced the same 2,722 failures. Measured throughput
was approximately 66 thousand, 7.11 million, and 9.21 million shots/second,
respectively. A separate cold/warm cache run reported 1.350 ms execution cold
and 1.034 ms warm for the listed 10,000-shot workload.

The Triton comparison could only measure CPU references: for the medium
workload NumPy took 0.3323 ms and PyTorch CPU 0.1484 ms; for the large workload
they took 1.1091 ms and 0.4593 ms. Triton was explicitly unavailable, so no
Triton timing or speedup is reported.

## Evidence-backed gaps

1. The desired GPU target is not reproducible in the current session because
   CUDA device access is blocked at the operating-system boundary.
2. The concrete and symbolic planners are separate and use different cost
   models; neither consumes measured backend timing.
3. `HardwareProfile` and `beam_width` currently do not affect concrete-plan
   selection, despite names suggesting otherwise.
4. Analytic byte and peak-memory estimates exist, but no general execution
   path records measured memory traffic or profiler counters.
5. The only custom contraction kernel is the narrow canonical batched matmul;
   it is not a general tensor-contraction lowering.
6. Benchmark scripts print useful results but do not share one versioned,
   machine-readable environment/result schema.
7. CI validates CPU behavior and optional Qiskit functionality, but not CUDA.

## Smallest high-value next step

Do not change performance-critical code yet. First restore CUDA visibility in
the execution environment and run the existing, already-tested GPU benchmarks
on the current commit:

```bash
PYTHONPATH=src python benchmarks/benchmark_triton_batched_matmul.py
PYTHONPATH=src python benchmarks/benchmark_three_qubit_gpu.py \
  --shots 1000 10000 100000 1000000 --batch-size 262144
PYTHONPATH=src python benchmarks/benchmark_three_qubit_fused_gpu.py
```

Capture cold and warm timing, fallback/selection reason, numerical error,
peak allocated memory, phase timings, and the exact software/device versions.
That measurement will identify whether the next code change should target
kernel execution, launch overhead, memory movement, or planning. Until that
baseline exists, choosing any of those paths would be speculative.
