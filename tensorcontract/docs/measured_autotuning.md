# Measured backend selection

Stage 11 implements measured selection only for the canonical contiguous
batched matrix multiplication

```text
bik,bkj->bij
```

It does not autotune arbitrary contractions or alter planner/runtime dispatch.
The implementation is in `src/tensorcontract/autotune.py` and builds on the
Stage 10 compatibility registry.

## Safety order

`BatchedMatmulAutotuner` applies decisions in this order:

1. Reject any non-canonical equation or incompatible rank-3 shapes.
2. Ask `KernelCandidateRegistry` to enforce backend availability, device,
   exact dtype, precision policy, layout, workspace/memory budget, and
   deterministic mode.
3. Run one untimed numerical validation against the supplied trusted
   reference.
4. Reject a candidate that fails or exceeds the configured `rtol`/`atol`.
5. Measure only the remaining candidates using warmups, repeated samples,
   explicit synchronization boundaries, and median wall-clock latency.
6. Select minimum measured median latency, with candidate ID as a stable tie
   breaker.

Stage 18 additionally accepts `NumericalPolicy`. It validates declared storage
and accumulation dtypes, deterministic mode, explicit TF32 state, and measured
output bounds before timing. Rejected candidates retain the measured metric and
human-readable threshold failure. See `docs/numerical_policy.md`.

This follows the repository's existing microbenchmark discipline. There was no
reusable object literally named “Stage 03 harness,” so Stage 11 extracts the
smallest shared `MeasurementHarness` rather than importing a benchmark script.

## Persistent key and cache

`AutotuneCache` is a versioned JSON file. Each SHA-256 tuning key contains:

- GPU model and compute capability;
- CUDA version and sorted library versions;
- both input shapes and element strides;
- dtype and contraction equation;
- effective workspace budget (total memory budget minus already-live bytes);
- precision policy name, allowed dtypes, `rtol`, and `atol`;
- deterministic-mode requirement;
- the exact compatible/runnable candidate IDs;
- tuning format version.

Cache writes use a temporary sibling followed by replacement. A cache hit
returns the stored candidate measurements without executing or timing kernels
again. Invalid schema versions and modified key hashes are rejected.

## CUDA benchmark

Run twice to see a measured first result followed by persistent reuse:

```bash
PYTHONPATH=src python3 benchmarks/autotune_batched_matmul.py \
  --cache benchmarks/results/autotune-cache.json
PYTHONPATH=src python3 benchmarks/autotune_batched_matmul.py \
  --cache benchmarks/results/autotune-cache.json
```

The benchmark compares `torch.matmul` with the repository's existing Triton
batched-matmul kernel when Triton is installed. It prints every validated
median, relative error, selected candidate, key digest, and cache-hit status.
When CUDA is unavailable it reports that fact and writes no fake record.

## Limitations

- Only contiguous CUDA FP16/FP32 canonical batched matmul is registered by the
  CUDA helper. General einsum, transposed inputs, autograd, other dtypes, and
  other equations are outside this stage.
- Candidate determinism is conservative. The current CUDA candidates are not
  admitted when deterministic mode is required because backend- and
  device-specific determinism has not been established.
- Measurements are local observations, not portable performance guarantees.
- The device fingerprint records versions exposed by PyTorch and Triton. A
  separately exposed cuBLAS build identifier is not currently available in
  the project API.
- The JSON cache is process-persistent but does not implement inter-process
  locking. Concurrent writers should use separate cache files.
