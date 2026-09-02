# GPU Energy Bench

A `pytest`-style Streamlit app for measuring and reducing GPU energy.

## Install
```bash
pip install -r gpu_energy_bench/requirements.txt
```

## Run
```bash
streamlit run gpu_energy_bench/streamlit_app.py
```

For a reproducible CLI report:
```bash
cd gpu-watt-watcher
python -m gpu_energy_bench.cli info
python -m gpu_energy_bench.cli run --outdir gpu_benchmark_output \
  --vcd ../simplestart/wave.vcd
```
This writes `report.json`, a flat `results.csv`, and raw telemetry CSV files.
Use `--tests matmul_medium_fp32 matmul_large_fp16` to select tests. A CPU run
(`--device cpu`) is only a functional smoke test and deliberately reports GPU
energy as unavailable.

Analyze Verilog switching separately:
```bash
python -m gpu_energy_bench.cli vcd ../simplestart/wave.vcd
```

Replay the `simplestart/alu.sv` waveform as a GPU workload:
```bash
python -m gpu_energy_bench.cli rtl-gpu \
  --size-mb 512 --trace-repetitions 100 --outdir gpu_rtl_output
```
The VCD operation sequence (`add`, `subtract`, `and`, `xor`) is decoded and
each 8-bit ALU event is expanded across large CUDA `uint8` tensors. This retains
the RTL operation ordering while creating enough parallel data movement to
measure GPU bandwidth, board energy, and integer GOP/s. Add `--regenerate` to
compile `simplestart/alu.sv` and `sim_main.cpp` with Verilator and recreate
`wave.vcd` before the run.

The resulting `rtl_gpu_report.json` contains RTL toggles, GPU telemetry-derived
energy, J/trace, and correlation-normalized J/RTL-toggle. The latter is not the
physical energy of a Verilog transition: the RTL and GPU are different
implementations, and the VCD is being used only as the workload definition.

Run the focused memory/data-movement experiment matrix:
```bash
python -m gpu_energy_bench.cli memory \
  --size-mb 512 --repetitions 50 --outdir gpu_memory_output
```
It compares contiguous copy, strided reads (4/16/64), and the same `addcmul`
expression as one fused kernel versus two unfused kernels. The report quantifies
effective GB/s, J/GB, stride slowdown, fusion speedup, and energy reduction. A
matmul reference supplies measured compute throughput; compute GFLOP/s divided
by copy GB/s gives an empirical roofline ridge point in FLOP/byte. Kernels below
that arithmetic intensity are classified as memory-bandwidth-bound.
Choose a working set larger than cache but safely below available VRAM. This
matrix allocates several tensors, so reduce `--size-mb` if needed.
VCD toggles are a switching-activity proxy, not watts. Converting activity to
power requires capacitance, voltage, clock frequency, and a characterized
technology/library (for example an ASIC power flow or FPGA vendor power tool).

## What the numbers mean

| Metric | Meaning |
|---|---|
| FLOP/s | Algorithmic FLOP count divided by synchronized kernel time |
| Joules | Trapezoidal integral of NVML board-power samples |
| J/GFLOP | Measured board energy divided by useful algorithmic work |
| Output entropy | Shannon entropy of sampled result bytes; catches degenerate work, not heat |
| VCD bit toggles | RTL switching proxy; not a GPU power measurement |

For strided tests, reported bandwidth uses *useful requested bytes*. Actual
DRAM traffic can be substantially higher because an access may fetch a complete
cache line. Confirm physical DRAM traffic and cache hit rates with Nsight
Compute counters such as DRAM bytes/throughput and L2 sectors.

For stable measurements, make each test last at least several seconds, close
other GPU users, run multiple trials, and compare medians. NVML measures board
power and may omit host CPU, PSU losses, and other system components. For
whole-system energy, pair the suite with an external power meter.

## Energy-reduction workflow

1. Establish FP32 correctness and output-entropy baselines.
2. Compare FP16/BF16 and larger batches at equivalent output quality.
3. Use `power_sweep.py` to test supported power caps and retain Pareto-optimal
   time/energy points.
4. Profile the winning configurations with Nsight Compute; use hardware
   counters to decide whether the limit is compute, DRAM, cache, or occupancy.
5. Re-run after warm-up and report median J/work plus variability.

## Layout
| File | Role |
|---|---|
| `nvml_utils.py`  | Robust NVML snapshot + power-limit control (extends `firstbasic.py`) |
| `telemetry.py`   | Threaded sampler + energy integration (extends `storedata.py`) |
| `kernels.py`     | Kernel registry. **Add new kernels here** with `register("name", fn)` |
| `registry.py`    | Test specs + threshold evaluation (PASS/FAIL) |
| `runner.py`      | Glue: kernel + telemetry → unified `RunMetrics` |
| `storage.py`     | SQLite store of every run for cross-config comparisons |
| `tests.yaml`     | **Edit this** to declare tests + thresholds |
| `streamlit_app.py` | UI (6 tabs: Info, Benchmark, Tests, Telemetry, Power, History) |

## Adding a kernel
```python
# in kernels.py
def _my_kernel(device, **params) -> KernelResult:
    # ... warmup, torch.cuda.synchronize(), time, count flops ...
    return KernelResult(elapsed_s=..., flops=..., repetitions=...)
register("my_kernel", _my_kernel)
```
Then reference it from `tests.yaml`.

## Energy-reduction experiments
1. **Power cap sweep**: in *Power limits*, set 150 W → 200 W → 250 W; rerun the same test each time; in *History*, the Time-vs-Energy scatter shows the Pareto front.
2. **Size sweep**: vary `size` in `tests.yaml`, look at *Energy per GFLOP vs size*.
3. **Precision sweep**: duplicate a test with `dtype: float16` / `bfloat16` and compare J/GFLOP.

## Notes
- `set_power_limit` shells out to `nvidia-smi -pl` and may need `sudo` (toggle in UI). If it fails, the app stays read-only.
- All NVML reads degrade to `N/A` instead of crashing (fan, p-state, power constraints often unsupported on consumer cards).
- Energy is computed by trapezoidal integration of sampled power; raise the telemetry rate in the sidebar for short kernels.
