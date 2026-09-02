# Stage 17: evidence-gated Triton kernel

Stage 17 does not add a speculative kernel. The repository already contains a
narrow kernel with profiler evidence:
`_three_qubit_qec_trajectory_kernel` in
`src/tensorcontract/backends/triton.py`. It fuses counter-based random-number
generation, three-qubit repetition-code decoding, and aggregate reduction.
Only two integer counters are written to global memory instead of materializing
all per-shot trajectory arrays.

## Why this target

The existing RTX 4060 Laptop GPU measurements report warm fused times of
0.512/0.406/0.386/0.697 ms for 1K/10K/100K/1M shots, compared with eager
PyTorch CUDA times of 1.230/0.940/1.246/2.845 ms. Generated PTX inspection for
that specialization found two global atomics and no ordinary global or local
loads/stores. The 1K cold call took 0.376 seconds including compilation, so the
kernel is not presented as beneficial for one-off execution. These are local
measurements, not a portable performance claim.

The Stage 17 work formalizes this existing evidence-backed kernel rather than
adding an unrelated contraction kernel without measurements.

## Selection and restrictions

`create_qec_trajectory_kernel_registry()` contains separate eager PyTorch and
fused Triton candidates for the operation `qec-trajectory-aggregate`. The
Triton candidate is compatible only when all of the following hold:

- CUDA and the optional Triton backend are available;
- fusion is explicitly enabled;
- only aggregate counters are requested (`return_samples=False`);
- the block size is 64, 128, 256, or 512;
- the shot count is no greater than `(2**31 - 1) // 3`;
- the logical trajectory shape is `(batch, 4)` and aggregate output shape is `(2,)`;
- the execution dtype is the kernel's fixed float32 probability/RNG path;
- the workload is the supported three-qubit correlated-XXX trajectory model.

Incompatible requests select the high-level PyTorch CUDA candidate. Runtime
construction or launch failures also fall back to PyTorch and report the
reason. The custom kernel is never a candidate for general tensor
contractions.

For a fixed seed, base-shot counter, probabilities, chunking, and supported
launch schedule, trajectory generation is reproducible. Integer additions to
the two int32 aggregate counters are order independent while the documented
shot-count bound prevents overflow. The kernel does not return per-shot
samples and has no autograd contract.

## Reproducible profiling

Run the current NumPy, eager CUDA, and fused Triton comparison with synchronized
cold measurements and warm medians:

```bash
PYTHONPATH=src /usr/bin/python3 \
  benchmarks/benchmark_three_qubit_fused_gpu.py \
  --shots 1000 10000 100000 1000000 \
  --batch-size 262144 --warm-repeats 9 \
  --output-json benchmarks/results/stage17-qec-kernel.json
```

The JSON file records the individual warm timing samples, medians, compilation
time, kernel count, register/spill/shared-memory observations when available,
accuracy against the exact logical rate, and the registry selection reason.
Random generation and reduction are fused and therefore cannot be timed as
separate phases. The phase profiler is specific to this Monte Carlo workload;
it is not silently represented as a symbolic-IR execution trace.

Compare results only under the same device, software versions, shot count,
batch size, seed, and synchronization policy. A fused-kernel improvement on
this workload does not establish a general Triton or TensorContract speedup.
