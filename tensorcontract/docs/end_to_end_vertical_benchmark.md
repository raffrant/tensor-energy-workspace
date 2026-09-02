# Stage 19: end-to-end vertical benchmark

Stage 19 uses one fixed scientific workload: the ground-state energy of a
four-site, open, spin-1/2 Heisenberg chain,

\[
H = \sum_{i=0}^{2} \mathbf{S}_i \cdot \mathbf{S}_{i+1}.
\]

The benchmark obtains the exact ground state by dense diagonalization,
decomposes it exactly into an MPS with bond dimensions `(2, 4, 2)`, and builds
the scalar tensor network `<MPS|H|MPS>`. Dense diagonalization is the trusted
small-system reference. The benchmark-local SVD and dense Hamiltonian are not
new public algorithm APIs and are not presented as scalable methods.

The measured path is:

```text
four-site state → MPS tensors → TensorNetwork/SymbolicGraph IR
  → contraction and slicing decision → liveness/memory estimate
  → kernel compatibility decision → backend execution
  → energy scalar → exact-diagonalization validation
```

## Reproducible commands

Run the portable CPU baseline:

```bash
cd /home/raf/adap/tensorcontract
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src python3 benchmarks/benchmark_vertical_mps.py \
  --device cpu --warmup 5 --repeats 30 \
  --output-dir benchmarks/results/stage19-cpu
```

First identify the Python environment where `torch.cuda.is_available()` is
true. CUDA availability is interpreter-specific; an environment with CuPy but
without PyTorch cannot run the planned-PyTorch comparison.

```bash
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

Run the CUDA comparison with that same interpreter:

```bash
cd /home/raf/adap/tensorcontract
PYTHONPATH=src python3 benchmarks/benchmark_vertical_mps.py \
  --device cuda --warmup 20 --repeats 200 \
  --memory-budget-bytes 65536 \
  --output-dir benchmarks/results/stage19-rtx4060
```

`--device cuda` fails if CUDA is unavailable. It never silently falls back to
CPU. `--device auto` selects CUDA when PyTorch exposes it and records an
explicit CPU fallback otherwise.

Install optional competitors only when they are intended to be measured:

```bash
python3 -m pip install -e '.[torch,planning,cutensornet,triton]'
```

cuTensorNet additionally requires a compatible NVIDIA driver and cuQuantum
runtime. An installed Python package is not treated as proof that its GPU
runtime works.

## Report contract

The command writes `report.json` and `report.md`. Every requested comparison
has one row with one of four statuses:

- `measured`: execution completed and an error was computed;
- `unavailable`: a required package or device is absent;
- `unsupported`: the installed backend does not support this operation;
- `failed`: the path was eligible but raised an execution error.

The current repository has no registered “hybrid” backend. That row is
therefore marked unavailable; no existing backend is relabeled as hybrid. The
current Triton contraction kernel accepts canonical real batched matrix
multiplication only. The complex, irregular MPS network is marked unsupported
rather than silently executing its PyTorch fallback and calling that a Triton
measurement.

The JSON includes the TensorContract execution trace when planned PyTorch runs.
Timing fields have these boundaries:

- planning time is explicit path or TensorContract planning;
- compilation time is zero only for an explicitly eager path with no separate
  compilation phase, and `null` when a library does not expose the phase;
- cold time is the first synchronized resident-input invocation;
- warm cached time is the median of synchronized invocations after warm-up;
- end-to-end time includes backend-specific planning plus input transfer,
  execution, and result materialization where those phases apply;
- MPS construction time is reported once at task level so it is not duplicated
  across backend rows.

CUDA peak memory is the increase in PyTorch peak allocated bytes above the
resident baseline. It is not total process or driver memory. cuTensorNet
workspace is unavailable through the current high-level adapter and is not
guessed. CPU peak memory is `null` because the NumPy backend has no native
peak-memory telemetry.

Explicit host/device payload bytes are reported for CUDA end-to-end calls.
“Effective bandwidth” is analytical tensor traffic divided by measured warm
time; it is a derived planning metric, not an Nsight or hardware-counter DRAM
measurement. Framework-internal kernel counts remain `null` where the
framework does not expose them. TensorContract kernel counts are analytical
plan-operation counts.

Hardware energy is always `null` in this benchmark. A short before/after power
sample would not be a reliable energy measurement. Energy should be added only
with a calibrated device energy counter and a sufficiently long repeated
measurement window.

## Interpreting wins, losses, and inconclusive results

Only rows that meet the common relative-error target are eligible for timing
comparison. The report names the fastest measured path on the selected device.
For direct PyTorch versus TensorContract planned PyTorch, a warm-time ratio
below `0.95` is reported as a local win, above `1.05` as a local loss, and the
interval between them as inconclusive. These labels apply only to this fixed
workload, machine, software environment, and run.

The small network is dominated easily by dispatch and synchronization. It is
scientifically checkable and useful for validating the whole compiler path,
but it cannot establish general GPU throughput, scaling, or a competitive
advantage claim.

## Slicing behavior

The default 64 KiB budget is large enough for the unsliced four-site network.
The report still records peak memory before and after the slicing decision and
the decision reason. A CPU-only correctness check forces a 2,000-byte budget,
selects exact closed-index slicing, and verifies the same observable.

The current symbolic PyTorch executor does not execute the concrete planner's
sliced plan. If a user forces slicing through a smaller command-line budget,
the planned-PyTorch row is marked unsupported. Reporting that limitation is
preferable to measuring an unsliced execution that violates the selected plan.
