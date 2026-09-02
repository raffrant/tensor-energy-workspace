# Ship the GPU Energy Lab

## 1. Verify and build

```bash
cd gpu-watt-watcher
python -m gpu_learning_lab.ship doctor --build
```

`cuda_available` must be `true` for measurement. Compilation can still be
validated on a machine where device access is unavailable.

## 2. Establish a baseline

```bash
python -m gpu_learning_lab.ship run \
  --suite both --trials 10 --elements 16777216 --repetitions 100 \
  --out gpu_learning_output/baseline.json
```

The basic suite covers launch, copy, vector, stride, fusion, reduction and
tiled matmul. The advanced suite adds:

- eager versus CUDA Graph versus persistent/fused replay of the
  `simplestart` ALU operation sequence;
- uniform versus divergent warps;
- dependent-load working sets from 4 KiB through 32 MiB;
- FP32 versus FP16 storage/traffic;
- pageable versus pinned host-to-device transfer.

## 3. Capture hardware counters

```bash
python -m gpu_learning_lab.ship profile \
  --suite advanced --experiment divergence \
  --out gpu_learning_output/ncu_divergence.json
```

The profiler adapter stores raw Nsight output and parsed counter rows. Profile
one experiment at a time: replay-based profilers perturb timing and should not
be used as the latency result.

## 4. Test a candidate optimization

```bash
python -m gpu_learning_lab.ship run \
  --suite both --trials 10 \
  --out gpu_learning_output/candidate.json

python -m gpu_learning_lab.ship gate \
  --baseline gpu_learning_output/baseline.json \
  --candidate gpu_learning_output/candidate.json \
  --max-latency-regression 0.05 \
  --max-energy-regression 0.03
```

The gate fails if correctness fails, median latency regresses by more than 5%,
or estimated kernel energy regresses by more than 3%.

## 5. Run safety diagnostics

```bash
cd gpu_learning_lab/cuda
make debug
compute-sanitizer --tool memcheck ./gpu_lab --experiment all --elements 1048576
compute-sanitizer --tool racecheck ./gpu_lab --experiment reduction --elements 1048576
make clean && make
```

## Measurement boundary

CUDA events provide device execution time. The shipped Python runner samples
NVML over each native experiment and estimates per-row energy using the
experiment-average power multiplied by that row's CUDA time. This is useful for
screening, but not an audit-grade per-kernel energy measurement. Final customer
claims should use longer isolated ranges and whole-system external metering.

All energy comparisons require golden correctness. Treat VCD activity,
algorithmic bytes and FLOPs as labeled models; use physical counters and meters
when claiming physical behavior.
