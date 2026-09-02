# GPU Energy Learning Lab

This lab pairs high-level PyTorch experiments with explicit CUDA C++ kernels.
Every timed experiment follows the same sequence:

1. allocate once;
2. initialize deterministic inputs;
3. warm up the runtime and kernel;
4. synchronize;
5. measure repeated steady-state work;
6. synchronize again;
7. validate against a golden result;
8. report useful operations, minimum bytes, arithmetic intensity, latency,
   throughput, and (when NVML is available) board energy.

## PyTorch path

```bash
cd gpu-watt-watcher
python -m gpu_learning_lab.pytorch_gpu_lab --list
python -m gpu_learning_lab.pytorch_gpu_lab --experiment all \
  --size 16777216 --repetitions 100 --out gpu_learning_output/pytorch.json
```

Experiments:

- `launch`: empty-operation launch/dispatch overhead;
- `copy`: device-to-device streaming bandwidth;
- `stride`: useful bandwidth under non-coalesced access;
- `fusion`: eager intermediates versus one compiled expression;
- `reduction`: synchronization-heavy, low-output data processing;
- `matmul`: high-arithmetic-intensity compute reference.

## CUDA C++ path

```bash
cd gpu_learning_lab/cuda
make
./device_info
./gpu_lab --experiment all --elements 16777216 --repetitions 100
```

Each output line is JSON. The CUDA implementation uses events for device
elapsed time and validates output against a CPU or closed-form golden result.

Useful diagnostic builds:

```bash
make debug
compute-sanitizer --tool memcheck ./gpu_lab --experiment all --elements 1048576
compute-sanitizer --tool racecheck ./gpu_lab --experiment reduction --elements 1048576
ncu --set roofline -o gpu_lab_roofline ./gpu_lab --experiment all
```

## Interpretation

Arithmetic intensity is useful operations divided by minimum algorithmic
bytes. A kernel below the measured roofline ridge is bandwidth-bound. Reducing
bytes through fusion, reuse, layout, or precision is then more useful than
adding compute occupancy. A kernel above the ridge is more likely compute-bound.

Overlapping a copy with computation can reduce latency, but does not remove the
data transfer. Always report both end-to-end joules and steady-state kernel
joules.

See [GOLDEN_GPU_CRASH_BOOK.md](../docs/GOLDEN_GPU_CRASH_BOOK.md) for the
hardware model, failure playbook, and company-oriented measurement principles.

## Shipped workflow

The integrated runner builds both native suites, repeats trials, aggregates
median/p95 latency, samples NVML, parses Nsight Compute CSV, and enforces
correctness/latency/energy regression gates:

```bash
python -m gpu_learning_lab.ship doctor --build
python -m gpu_learning_lab.ship run --suite both --trials 10
python -m gpu_learning_lab.ship profile --suite advanced --experiment divergence
python -m gpu_learning_lab.ship gate --baseline baseline.json --candidate candidate.json
```

See [SHIP.md](SHIP.md) for the complete release workflow and measurement
limitations.

## Tensor-network QR/SVD lab

Run controlled spectra, aspect ratios, dense SVD, randomized low-rank SVD, QR,
and an MPS/TEBD bond-dimension sweep:

```bash
python -m gpu_learning_lab.tensor_network_lab \
  --mode all \
  --dimensions 128 256 512 1024 \
  --aspects 0.25 1 4 \
  --spectra exponential power two_scale flat \
  --tolerances 1e-2 1e-3 1e-4 \
  --max-bonds 8 16 32 64 128 256 \
  --max-accumulated-error 1e-3 \
  --objective energy \
  --out gpu_learning_output/tensor_network_report.json
```

The decomposition sweep reports reconstruction/orthogonality error, retained
rank, entropy, latency, estimated FLOPs, peak memory, and energy. Full SVD
truncation only saves downstream storage; `svd_lowrank` is included because a
rank-aware algorithm can also save decomposition work.

The MPS workload performs alternating two-site TEBD updates and SVD compression.
It selects the lowest-energy bond cap satisfying the accumulated discarded
weight constraint. For dimension-alignment experiments, explicitly compare
nearby sizes such as `120 128 136 248 256 264`; do not treat different matrix
sizes as equivalent scientific problems.

## Optimal tensor-contraction paths

Benchmark deliberately scrambled `einsum` networks:

```bash
python -m gpu_learning_lab.contraction_path_lab \
  --networks mps_scrambled seed_scrambled tree_scrambled \
  --bonds 4 8 16 32 64 \
  --strategies left greedy dp optimal \
  --repetitions 20 \
  --reuse-count 1000 \
  --max-intermediate-mb 512 \
  --objective energy \
  --out gpu_learning_output/contraction_path_report.json
```

The lab compares:

- fixed left-to-right merging;
- greedy selection of the cheapest next pair;
- dynamic programming over contraction subproblems;
- exhaustive optimal search for these small networks.

It reports path-planning time separately from execution, caches an
`opt_einsum.contract_expression`, and amortizes planning over the declared reuse
count. Results include modeled FLOPs, peak and total intermediate sizes,
latency, energy, final-state entropy, and relative error against the DP result.
Every pairwise step also reports the number and dimension product of eliminated
legs, output-leg count, output elements, GEMM-like batch/M/N/K dimensions,
read/write traffic proxy, arithmetic intensity, and tensor-core-friendly
multiple-of-eight alignment.

For low latency, compute and cache the path once per expression/shape/dtype.
Use exact or dynamic-programming search for small stable networks, and greedy
search for larger networks where exhaustive planning becomes prohibitively
expensive. The lowest-FLOP path is not guaranteed to be the lowest-latency GPU
path, so the final recommendation uses measurements among correct results.
Paths whose modeled peak intermediate exceeds the safety limit are reported
but not executed, preventing a deliberately poor baseline from causing OOM.

## XYZ quantum dynamics

Simulate a multiqubit state as a rank-`N` tensor with physical dimension two:

```bash
python -m gpu_learning_lab.quantum_dynamics_lab \
  --backend both --build-native \
  --qubits 12 16 20 24 \
  --steps 4 8 16 32 64 \
  --total-time 1.0 \
  --jx 1.0 --jy 0.8 --jz 1.2 --hz 0.3 \
  --order 2 \
  --initial plus \
  --random-middle \
  --max-infidelity 1e-4 \
  --max-observable-error 1e-3 \
  --objective energy \
  --out gpu_learning_output/quantum_xyz_report.json
```

Both implementations support arbitrary two-qubit legs, including non-adjacent
and periodic bonds. The PyTorch implementation uses tensor `movedim` plus a
4-by-rest reshape; the CUDA kernel maps those legs to two arbitrary state-vector
bits and assigns one thread to each four-amplitude block.

The simulator provides first- and symmetric second-order Trotter splitting,
open or periodic XYZ coupling, a longitudinal field, zero/plus/GHZ
initialization (plus random states in PyTorch), and seeded pseudo-random
two-qubit Pauli-rotation layers inserted at the middle of evolution.

For small open systems, Trotter output is checked against dense exact
Hamiltonian evolution. Larger systems use convergence of energy and
entanglement entropy against the finest requested step count. The recommended
step count is the lowest-energy or lowest-latency configuration satisfying the
chosen accuracy bound. State-vector memory grows as `2^N`; the native runner
refuses allocations using more than 80% of currently free VRAM.
