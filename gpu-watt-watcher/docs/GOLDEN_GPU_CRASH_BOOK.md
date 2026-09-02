# The Golden GPU Crash Book

## Purpose

This is a compact operating manual for understanding GPU hardware, diagnosing
failures, and building an energy-efficiency product. The primary metric is:

> joules per correct result, subject to a latency/service-level constraint

Low power with a long runtime can consume more energy. High utilization can
finish sooner, but maximum clocks can sit beyond the best energy-efficiency
point. Always measure the complete time-energy-quality trade-off.

## 1. Hardware mental model

A GPU contains many streaming multiprocessors (SMs). An SM schedules groups of
32 CUDA threads called warps. Threads in a warp execute the same instruction;
divergent branches serialize paths.

Within and around each SM:

- registers are private to a thread and extremely fast;
- shared memory is explicitly managed, on-SM storage shared by a block;
- L1 and L2 caches retain recently used data;
- device DRAM/VRAM is large but expensive in latency and energy;
- PCIe or an interconnect moves data between host and device;
- tensor, floating-point, integer, load/store, and special-function pipelines
  execute different instruction classes.

The scheduler hides latency by switching to another ready warp. It does not
make memory access free. Occupancy is the number of resident warps relative to
the hardware limit; maximum occupancy is not automatically maximum efficiency.

## 2. The energy equation

Board energy is the time integral of board power:

```text
energy_J = integral(power_W dt)
```

Useful normalized metrics include:

```text
J/result, J/token, J/image, J/GFLOP, J/GB, results/J
```

Board telemetry does not include the CPU, network, storage, PSU losses, or
cooling. A company-level energy claim should clearly specify its measurement
boundary and use an external meter for whole-system validation.

Dynamic switching energy is approximately related to:

```text
activity × capacitance × voltage² × frequency
```

The VCD toggles under `simplestart` describe activity, but do not provide the
capacitance or physical implementation needed to calculate watts.

## 3. Kernel lifecycle: initialize correctly

Never mix these phases unintentionally:

1. process and CUDA context initialization;
2. module loading/JIT compilation;
3. allocator and tensor creation;
4. library autotuning;
5. warmup;
6. steady-state timed execution;
7. validation and result transfer;
8. teardown.

Report cold-start and steady-state measurements separately. For steady state:

- allocate buffers once;
- initialize deterministic input once;
- warm up until latency and clocks stabilize;
- place CUDA events immediately around repeated device work;
- synchronize the stop event before reading time;
- do validation outside the timed section;
- run enough work to obtain multiple power samples;
- repeat complete trials and report median plus dispersion.

CUDA operations are asynchronous. CPU wall-clock timing without synchronization
usually measures submission rather than completion.

## 4. Roofline reasoning

Arithmetic intensity is useful operations divided by physical bytes transferred:

```text
AI = operations / bytes
ridge = peak operations/s / peak bytes/s
```

If `AI < ridge`, the kernel is likely bandwidth-bound. Improve reuse, layout,
fusion, precision, or reduce transfers. If `AI > ridge`, improve instruction
throughput, tensor-core use, parallelism, or algorithmic work.

The byte counts in this repository are algorithmic minimum/useful traffic.
Use Nsight Compute to observe actual DRAM and cache traffic.

## 5. Experiment ladder

Run these in order:

1. empty kernel: establishes launch overhead;
2. device copy: establishes streaming bandwidth;
3. vector add: adds simple arithmetic to three streams of data;
4. stride sweep: reveals coalescing and cache-line waste;
5. eager versus fused expression: prices intermediate tensors;
6. reduction: studies synchronization and low-output work;
7. tiled matmul: studies shared-memory reuse and high intensity;
8. PyTorch versus CUDA: separates framework and kernel behavior;
9. CUDA Graph/persistent replay: reduces repeated launch costs;
10. precision and power-cap sweeps: finds the quality-energy Pareto frontier.

Do not optimize a microbenchmark that is unrelated to customer workloads.
Maintain a small set of representative production traces.

## 6. Low-latency techniques

Test rather than assume:

- fuse pointwise chains;
- keep intermediates resident on the GPU;
- preallocate and reuse buffers;
- capture stable workflows with CUDA Graphs;
- use persistent kernels for repetitive queues/traces;
- batch tiny requests up to the latency limit;
- bucket input shapes to avoid recompilation;
- use pinned memory and asynchronous copies for unavoidable transfers;
- double-buffer to overlap independent transfer and compute;
- tile into shared memory for data reuse;
- use warp shuffles for warp-local reductions;
- choose the lowest precision that meets correctness/quality;
- use optimized vendor primitives before maintaining custom kernels.

Overlap hides time but does not eliminate bytes. Fusion and reuse actually
remove traffic.

## 7. Golden correctness policy

An energy improvement is invalid unless output quality remains acceptable.

For every optimization:

- use deterministic inputs;
- preserve an unoptimized golden implementation;
- compare absolute/relative error;
- detect NaN and infinity;
- compare task-level quality where numeric equality is inappropriate;
- test edge sizes, non-multiples of block size, zero length, and maximum size;
- record software, driver, device, clocks, and power cap with the result.

Never compare FP32 and quantized energy without reporting accuracy/quality.

## 8. Crash lookup table

| Symptom | Likely causes | First actions |
|---|---|---|
| `no kernel image` | binary lacks the GPU architecture | rebuild for the target SM; inspect `-gencode` |
| `invalid device function` | architecture/toolchain mismatch | check compute capability and build flags |
| `illegal memory access` | bad index, lifetime, or race | run Compute Sanitizer memcheck; add bounds checks |
| `misaligned address` | unsafe cast/vector load | inspect alignment and vector width |
| intermittent wrong result | data race or missing synchronization | racecheck/synccheck; validate stream/event dependencies |
| launch timeout | kernel too long on display GPU | reduce work, fix infinite loop, use compute GPU |
| out of memory | live tensors, fragmentation, oversized workspace | record peak allocation; reuse buffers; reduce batch |
| first run very slow | context/JIT/autotune/compile | separate cold and warm measurements |
| CPU timing near zero | asynchronous execution | use CUDA events or synchronize |
| low utilization | small kernels, CPU starvation, dependencies | timeline with Nsight Systems; batch/capture/fuse |
| high utilization, low FLOP/s | memory or instruction bound | roofline and memory workload analysis |
| bandwidth far below copy peak | stride, small size, cache behavior | verify coalescing, alignment, working-set size |
| fused kernel slower | register pressure or poor generated code | inspect registers, occupancy, spills, launch shape |
| NaN in FP16 | range/accumulation instability | scale inputs; accumulate in FP32; try BF16 |
| energy varies widely | thermal state, other processes, short trials | stabilize temperature; isolate device; lengthen trials |
| power samples missing | NVML/permissions/short run | verify `nvidia-smi`; increase duration/sample rate |
| GPU disappeared/Xid | driver/hardware/PCIe/thermal fault | preserve logs; inspect kernel log and NVIDIA diagnostics |

## 9. Diagnostic command ladder

Start cheap and increase depth:

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
./gpu_lab --experiment all --elements 1048576
compute-sanitizer --tool memcheck ./gpu_lab --experiment all --elements 1048576
compute-sanitizer --tool racecheck ./gpu_lab --experiment reduction --elements 1048576
ncu --set roofline -o roofline ./gpu_lab --experiment all
nsys profile -o timeline ./gpu_lab --experiment all
```

Useful evidence to preserve after a crash:

- exact command and inputs;
- stdout/stderr and exit status;
- last correct result;
- driver/runtime/tool versions;
- GPU identity and power/clock state;
- kernel/OS logs;
- sanitizer output;
- profiler report;
- source revision and compiler flags.

## 10. Common measurement traps

- counting warmup FLOPs but not warmup time, or the reverse;
- integrating power over allocation while timing only the kernel;
- claiming useful bytes are physical DRAM bytes;
- using average power multiplied by an unrelated elapsed interval;
- measuring kernels shorter than the telemetry period;
- allowing other processes on the GPU;
- comparing different thermal or clock states;
- reporting only the best trial;
- optimizing synthetic occupancy rather than customer work;
- ignoring CPU and transfer energy;
- presenting VCD toggles as physical GPU energy.

## 11. From laboratory to company

An energy-efficiency company needs a repeatable decision system, not a single
fast kernel. Build around:

1. **Measurement contract** — define system boundary, quality, latency, and work.
2. **Workload fingerprint** — shapes, precision, bytes, operations, reuse,
   dependency graph, launch sizes, and hardware counters.
3. **Experiment engine** — fusion, layout, precision, batching, capture,
   power-cap, and kernel configuration sweeps.
4. **Pareto optimizer** — retain configurations that are not dominated in
   latency, energy, cost, and quality.
5. **Regression gate** — reject changes that worsen J/result or correctness
   beyond policy.
6. **Fleet feedback** — calibrate by GPU model, software version, temperature,
   and production traffic.

Start with a narrow customer workload where energy cost is material and the
quality boundary is measurable. Examples include inference serving, embedding
retrieval, video processing, or scientific batch pipelines. Optimize end to end,
not only the most visible CUDA kernel.

## 12. Minimum trustworthy report

Every published result should contain:

- workload and input distribution;
- correct-result/quality criterion;
- GPU, driver, CUDA, framework, and kernel revision;
- batch/shape/precision;
- cold and steady-state latency;
- median and tail latency;
- mean/peak power and integrated energy;
- throughput and energy per useful result;
- physical or clearly labeled estimated bytes/operations;
- temperature, clocks, and power cap;
- number of trials and variability;
- measurement boundary and known omissions.
