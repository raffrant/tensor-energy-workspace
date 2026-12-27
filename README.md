# Tensor Energy Workspace

Tensor Energy Workspace combines two Python packages into a reproducible,
energy-aware tensor-contraction workflow:

- **TensorContract** plans and executes tensor contractions. It owns the
  versioned energy-profile schema, validates profiles, estimates plan energy,
  and can explicitly select the lowest estimated-energy feasible plan.
- **GPU Watt Watcher** measures steady-state NVIDIA GPU energy, benchmarks
  TensorContract candidate plans, fits nonnegative energy-model coefficients,
  and exports profiles that TensorContract can consume.

The packages remain separately installable. TensorContract does not import GPU
Watt Watcher and does not require CUDA, NVML, pandas, Plotly, or Streamlit.
Integration crosses the package boundary through a versioned JSON file.

```text
TensorContract networks and candidate plans
                    |
                    v
        GPU Watt Watcher calibration
       (CUDA execution + NVML measurement)
                    |
                    v
      versioned energy-profile JSON artifact
                    |
                    v
       TensorContract energy-aware planner
```

## Repository layout

```text
tensor-energy-workspace/
├── tensorcontract/       # planner, execution backends, profile model, tests
├── gpu-watt-watcher/     # telemetry, measurement, calibration, dashboard
└── README.md             # workspace guide
```

See [TensorContract's README](tensorcontract/README.md) and
[GPU Watt Watcher's README](gpu-watt-watcher/README.md) for package-specific
features and examples.

## What the integrated workflow does

The calibration workflow:

1. Builds several representative TensorContract networks.
2. Enumerates every real candidate plan produced for each network.
3. Reuses identical prepared inputs when comparing plans.
4. Keeps planning, allocation/transfers, compilation, warm-up, measured
   execution, and result validation as separate phases.
5. Synchronizes CUDA immediately before and after measured execution.
6. Uses NVML cumulative board-energy readings when supported, with
   trapezoidal integration of power samples as a fallback.
7. Rejects zero-energy, malformed, or insufficient-sample measurements.
8. Fits nonnegative coefficients from multiple calibration workloads.
9. Evaluates prediction error and plan-ranking agreement on held-out networks.
10. Writes detailed raw measurements separately from the compact profile.

TensorContract estimates a plan using:

```text
estimated energy (J)
  = joules_per_flop       * total_flops
  + joules_per_byte_moved * estimated_bytes_moved
  + joules_per_launch     * contraction_step_count
```

Correctness and configured memory limits remain hard constraints. Without both
an energy profile and the explicit energy objective, the planner retains its
normal selection behavior.

## Requirements

Common requirements:

- Python 3.10 or newer
- Linux or Windows for NVIDIA CUDA measurement
- A recent `pip` and virtual environment support

Real energy calibration additionally requires:

- An NVIDIA GPU and working NVIDIA driver
- `nvidia-smi` available in the shell
- A CUDA-enabled PyTorch build compatible with the installed driver
- NVML access through `nvidia-ml-py`

Check the environment before calibration:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The second command must print `True` for real GPU calibration.

## Installation

From the workspace root, create one environment for both packages:

```bash
cd tensor-energy-workspace
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e "./tensorcontract[torch,test]"
python -m pip install -e "./gpu-watt-watcher[app,test,tensorcontract]"
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

If the required Python executable is in a nonstandard directory, invoke it by
its real path when creating the environment, for example
`/usr/bin/python3 -m venv .venv`. Do not use a path such as `bin/usr` unless
that path actually exists on your machine.

Editable installation is important: it makes `tensorcontract` importable from
the calibration process and avoids `ModuleNotFoundError: No module named
'tensorcontract'`.

## Run a real calibration

Activate the shared environment, then run:

```bash
cd gpu-watt-watcher
tensorcontract-energy-calibrate \
  --backend torch \
  --dtype float32 \
  --min-duration 3 \
  --warmup 5 \
  --output profiles/tensorcontract-energy-v1.json \
  --raw-output profiles/tensorcontract-energy-raw-v1.json
```

The equivalent module command is:

```bash
python -m gpu_energy_bench.tensorcontract_calibration \
  --backend torch --dtype float32 --min-duration 3 --warmup 5 \
  --output profiles/tensorcontract-energy-v1.json \
  --raw-output profiles/tensorcontract-energy-raw-v1.json
```

Use a duration of several seconds so fixed overhead and the telemetry sampling
interval do not dominate the result. Run separate calibrations for each
backend/dtype/device combination that will be used for planning.

The profile contains device identity when available, backend, dtype,
measurement method, calibration timestamp and workload, fitted joules/FLOP,
joules/byte, and joules/launch coefficients, provenance, quality statistics,
and a stable content hash. The raw file contains per-plan order, cost metrics,
phase timings, measured runtime and joules, correctness error, and held-out
validation results.

Generated profiles and raw telemetry are machine-specific results. Review them
before sharing and do not commit them accidentally; the package ignores its
`profiles/` output directory.

## Exercise the workflow without NVIDIA hardware

The deterministic synthetic path validates orchestration, coefficient fitting,
export, and loading without claiming a physical energy measurement:

```bash
cd gpu-watt-watcher
tensorcontract-energy-calibrate \
  --synthetic \
  --backend torch \
  --dtype float32 \
  --output /tmp/tensorcontract-energy-synthetic-v1.json \
  --raw-output /tmp/tensorcontract-energy-synthetic-raw-v1.json
```

Synthetic artifacts are labelled as synthetic fixtures. They are useful for
tests and integration development, but must not be used as evidence of real
GPU energy or hardware efficiency.

## Use a profile in TensorContract

Load the profile with the expected backend and dtype, then enable the objective
explicitly:

```python
from tensorcontract.energy_calibration import EnergyProfile
from tensorcontract.planner import PlanConstraints, plan_contraction

profile = EnergyProfile.read_json(
    "gpu-watt-watcher/profiles/tensorcontract-energy-v1.json",
    backend="torch",
    dtype="float32",
)

# `network` is a tensorcontract.ir.TensorNetwork created by your application.
result = plan_contraction(
    network,
    PlanConstraints(
        energy_objective=True,
        energy_profile=profile,
        backend="torch",
        dtype="float32",
        max_memory_bytes=4 * 1024**3,
    ),
)

plan = result.selected
print(plan.estimated_energy_joules, "J")
print(plan.energy_profile_id)
print(plan.report())
```

Loading rejects unsupported schemas, altered hashes, malformed coefficients,
and requested backend/dtype mismatches. The selected plan and its steps report
energy in joules and include the profile identity used for the estimate.

To attach estimates without changing the default planner objective, supply
`energy_profile=profile` but leave `energy_objective=False`. To preserve the
original behavior completely, omit both fields.

## GPU Watt Watcher commands

Run the Streamlit telemetry dashboard:

```bash
cd gpu-watt-watcher
streamlit run gpu_energy_bench/streamlit_app.py
```

Run the benchmark CLI or inspect its commands:

```bash
gpu-energy-bench --help
python -m gpu_energy_bench.cli memory --size-mb 512 --repetitions 50
```

Telemetry charts remain available for power, temperature, utilization, memory,
and clocks. The reusable API is
`gpu_energy_bench.measurement.measure_execution`; callers should prepare,
compile, and warm up outside its measured callback, provide a direct CUDA
synchronization callback, and validate results afterward.

## Testing

After installing the editable packages, run focused integration tests first:

```bash
python -m pytest tensorcontract/tests/test_energy_profile.py \
  tensorcontract/tests/test_energy_calibration.py
python -m pytest gpu-watt-watcher/gpu_energy_bench/test_measurement.py \
  gpu-watt-watcher/gpu_energy_bench/test_tensorcontract_calibration.py
```

Then run both hardware-independent suites:

```bash
python -m pytest tensorcontract/tests
python -m pytest gpu-watt-watcher/gpu_energy_bench \
  gpu-watt-watcher/gpu_learning_lab
```

CUDA-specific tests may be skipped when a compatible GPU is unavailable. A
skip is not measured hardware validation. Deterministic mocked-NVML tests cover
cumulative-energy readings, power-integration fallback, invalid zero energy,
insufficient samples, synchronization boundaries, and warm-up exclusion.

## Measurement interpretation and limitations

- NVML measures GPU board energy or integrates board power. It does **not**
  measure CPU, RAM, storage, cooling, display, or whole-system energy.
- Cumulative NVML energy is preferred, but not every GPU/driver exposes it. The
  fallback integrates timestamped power samples with the trapezoidal rule.
- Very short measurements, zero energy, fewer than two valid fallback samples,
  and unavailable telemetry are invalid rather than silently reported as zero.
- Results depend on GPU model, driver, CUDA and library versions, temperature,
  clock state, laptop power mode, and competing GPU processes.
- The fitted linear model is an estimate. Recalibrate after changing hardware,
  backend, dtype, software stack, or workload family.
- Held-out validation is required to judge usefulness. A good fit on the
  calibration networks alone does not establish prediction or ranking quality.
- Current integrated execution calibration targets the Torch backend. The
  schema can represent other backends, but each needs a compatible real
  calibration workflow.
- The software never changes GPU power limits.

## Development and repository hygiene

Keep source, tests, and documentation in Git. Do not commit generated telemetry,
SQLite databases, calibration outputs tied to one machine, CUDA binaries,
Python caches, virtual environments, build directories, or test caches.

Before committing, inspect exactly what will be included:

```bash
git status --short
git diff --check
git diff --cached --stat
```

Typical contribution validation is:

```bash
python -m pytest tensorcontract/tests
python -m pytest gpu-watt-watcher/gpu_energy_bench \
  gpu-watt-watcher/gpu_learning_lab
```

Real GPU results should state the device, software versions, measurement
method, duration, sample count, validity, fallback reason if any, and held-out
prediction/ranking metrics. Never present synthetic fixtures or skipped CUDA
tests as measured validation.

## Interpreting calibration

From `gpu-watt-watcher`, run
`python -m gpu_energy_bench.tensorcontract_calibration --expanded` on an
exclusive GPU. Add `--synthetic` for a CPU workflow check with simulated energy.
The expanded suite keeps three training chains and two test chains, then
adds 27 test configurations with a three-legged core and three factor
matrices. These are configurations of one additional topology.

Calibration matches the CUDA ordinal to an NVML UUID. Process checks are
snapshots and may be unavailable. Reserve the board throughout the run.
For finite outputs with equal shape, the Frobenius error limit is
`atol * sqrt(size) + rtol * norm(reference)` against an FP64 contraction.
FP32 uses (2e-5, 2e-6) and FP16 uses (0.02, 0.005). Inspect the maximum
absolute error separately for localized errors. Relative error is undefined
for a nonzero result against a zero reference.

In the raw JSON, energy_regret is selected measured joules divided by best
measured joules minus one. Average regret weights workloads equally.
Inspect prediction error too. The FLOP, estimated byte and contraction-step
terms are fitted proxies. A zero coefficient can reflect correlated features
and does not establish zero hardware consumption.

## Choosing a contraction order

With an energy profile and `energy_objective=True`, networks with two to
eight tensors also explore up to `beam_width` partial orders per depth.
The planner retains greedy alternatives, removes repeated orders, applies
memory policy per candidate and prefers feasible unsliced plans. Sliced
plans reuse unsliced scores as heuristics. Neither the finite search nor
the linear cost model guarantees an optimum.

Calibration benchmarks up to three distinct orders per network, including
the default and the energy planner's actual choice on held-out inputs.
Training uses a FLOP-only search prior. Inspect `held_out_validation.rankings`
in the raw output. Positive `saved_vs_default_joules` favors the model.
Regret refers only to the measured shortlist. Single-pass calibration
is exploratory and cannot establish a reliable saving by itself.

For a repeated workload, run from `gpu-watt-watcher` on an exclusive CUDA GPU

```bash
python -m gpu_energy_bench.tune_orders --output runs/tuning.json
```

This checks the two example chains. To tune your own real, fully bound
network, use the Python API with the same tensor values and device you
intend to run. The FP64 CPU reference must fit in host memory.

```python
from gpu_energy_bench.tune_orders import tune
plan, evidence = tune(network, gpu=0, trials=3, seconds=2.0)
print(evidence["chosen"], evidence["noise"], evidence["order"])
```

The tuner tests the default and low-work alternatives, repeats the default
as a control and alternates measurement order. A replacement must beat
both controls in every round by a ratio greater than one plus the larger
of 5% and twice the largest relative control disagreement. Otherwise it
keeps the default. Reuse the returned plan with TensorContract's
`execute_torch(network, plan, bindings)` on matching inputs. Recheck after
changes in shape, dtype, device or software. Tuning itself consumes energy.
Divide tuning joules by savings per call to estimate break-even reuse.

## Use measured hardware counters for optimization

The standalone GPU Watt Watcher collector exports a separate counter
calibration report. This model predicts whole-board joules using a timed
call and Nsight Compute activity. Keep it separate from the FLOP/byte
profile used to plan a network before execution.

After installing TensorContract, inspect a watcher report with

```bash
python -m tensorcontract.counter_energy calibration.json --tolerance 0.001 --max-ms 30 --calls 1000 --setup-j 2 --stable-only
```

This example assumes 1,000 repetitions and a one-time cost of 2 J per
switch. Replace those assumptions with your application costs. The command
reports alternatives with positive projected net savings, grouped by run,
topology and duty cycle. Each alternative must already have passed the
watcher's repeated accuracy, control and noise checks. The latency limit
bounds the worst observed trial mean. The memory filter `--max-bytes`
uses PyTorch peak allocated bytes. Use `--gpu-uuid` with the exact report
identifier to narrow down multiple devices.

For your own already-profiled orders, use
`tensorcontract.counter_energy.shortlist` with the report's
`models["counters"]` and a mapping from order names to dictionaries
containing `seconds` per call and `features` as in the report observations.
Pass the GPU UUID, architecture, baseline name and desired count. The
shortlist preserves the baseline and prioritizes challengers for direct
measurement. It rejects missing model features and unfamiliar devices.
Confirm the result under the intended load before changing execution.

## Execute a verified order on CUDA

Install this checkout's `tensorcontract` package in the Python environment
used by the standalone GPU Watt Watcher. From the standalone repository
root, with the combined counter report and Nsight Compute available, run

```bash
python -m gpu_energy_audit.network --profile runs/combined.json --out runs/chain --calls 1000000
python -m gpu_energy_audit.network --reuse --out runs/chain
```

The example assumes one million future calls on fixed operands. It compares
the supplied left-to-right order with a model-selected alternative.
For real workloads call `gpu_energy_audit.network.optimize_network` with
a fully bound float32 TensorNetwork and an optional explicit pair order.
The returned `PreparedOrder` owns its GPU input snapshot. Call it repeatedly
without uploading the arrays again. The search applies to dense, unsliced
networks. Check measured results and overhead in `decision.json`.

`reload_network` reconstructs a plan on matching hardware and a matching
network structure. It checks the current numerical result against FP64.
The earlier energy measurements apply to the original workload. Retune
when values, precision, system load or power settings change materially.

### Power-state checks

Use `--stable-only` with `tensorcontract.counter_energy` for the standalone
watcher's calibration and SM sweep reports. This filter uses each alternative's
paired power states, so unrelated variants no longer invalidate a matched
comparison. Reports without pair-level evidence require one known state
for the whole case. The standalone `gpu_energy_audit.network` command also
accepts `--stable-only` when selecting or reloading a plan. Reload checks
the stored measurements. A fresh measurement is required to establish the
current power state.

### Calibration and measurement limits

Real TensorContract calibration warms each operation for at least 1.25 seconds
and requires a measured interval of at least one second. A readable cumulative
energy counter disables concurrent sample polling during that interval.
Zero power samples are expected with this method. If the closing counter read
fails, discard the measurement. Check the recorded method before pooling runs
with sampled-power results.

For new standalone reports look for `state_check` equal to `cap-duty-v2`.
Rebuild older reports from raw measurements to apply the tighter power-state
test. A model can have small average errors and still select the wrong plan.
Check held-out energy regret and verify the shortlist on the target GPU before
changing defaults.

### Hardware check for fallback metering

From the bundled gpu-watt-watcher folder, on an otherwise idle CUDA device
with a readable NVML energy counter, run the following in a fresh directory.

```bash
python -m gpu_energy_bench.verify_meter runs/meter
python -m gpu_energy_bench.meter_report runs/meter
```

Six processes vary input seeds and cover every order of three measurements.
Each uses 3,200 FP16 products of resident 2048 × 2048 matrices. The isolated
case reads only the cumulative counter. The fallback case deliberately makes
the counter unavailable to the measurement routine while polling real NVML
power. The shadow case also records the cumulative counter privately across
the same work to check agreement. Each result must pass the FP64 output
check at relative error 0.001. The sampler uses the nearest reading at the
edges and rejects intervals under one second, fewer than ten valid samples
or gaps longer than 2.5 polling periods.

Review meter-report.json for both same-window differences and separate-run
differences. The latter include changes in runtime, board state and polling
cost. Both APIs read the same board. Agreement cannot establish absolute
accuracy without an independent meter.

TensorContract requires a single measurement method across calibration
and validation. A successful meter check verifies execution, numerical
accuracy and coverage. Inspect the reported disagreement before interpreting
absolute joules or comparing energy across APIs.

## Reference measurement for a laptop or cluster pilot

From gpu-watt-watcher, reserve one GPU for the full run. Set CUDA_VISIBLE_DEVICES
through the scheduler as usual. The polling study and benchmark CLI match the
visible CUDA device to an NVML board by UUID. Process visibility can be
restricted, so confirm exclusive allocation separately. Do not assign shared
board energy to one tenant. The CLI run command isolates cumulative readings
from the sampler. With isolation, the temperature field covers readings at
the boundaries only and cannot establish the peak during execution.
Missing power peaks and utilization are left unavailable.

Start an independent synchronized power logger before collecting the study
and stop it after the last window. Use a meter covering the same electrical
boundary as the GPU. An outlet or chassis meter can support a separate total
system comparison. It cannot validate board-only accuracy.

```bash
python -m gpu_energy_bench.polling_study runs/polling --gpu 0
python -m gpu_energy_bench.polling_study runs/polling --report-only
python -m gpu_energy_bench.reference_meter runs/polling/study.json board.csv \
  --meter-id DEVICE-ID --uncertainty-pct 1 --sync-ms 5 --max-gap-ms 20 > comparison.json
```

Use the actual meter calibration uncertainty, clock alignment bound and
acceptable sample gap. Numbers in this example are illustrative. Supply
a CSV with header `utc_ns,watts,gpu_uuid,scope`. Each row contains an integer
Unix timestamp in nanoseconds, instantaneous power in watts, the exact
UUID in study.json and the literal `gpu_board`. Retain the original logs
and calibration record. The report uses piecewise linear interpolation
and rejects gaps and missing edges. The envelope accounts for the specified
fractional uncertainty and possible shifts of either window boundary.
It does not cover unobserved transients or aliasing. Bias is relative to
the external trace. The tool does not fit corrections or certify a device.

The four measurement modes are diagnostic. Each uses 3,200 products of
2048 × 2048 resident FP16 matrices per window with an FP64 reference.
They compare isolated cumulative energy, a power-only query every 50 ms
and full snapshots with 50 or 200 ms waits. Actual periods include query
time. Four blocks balance order and position. Review each method separately.
A changed counter under polling can signal interference, workload variation
or a driver issue. Independent evidence is required to distinguish them.

The live benchmark runner uses sampled energy only when collecting charts.
Short live runs may have no valid energy result. Use longer workloads for
sampling. The CLI run command requests isolated energy instead. Keep
results from the two methods separate.

### Validate paired workload savings with a board meter

The reference_meter command also accepts the standalone watcher's
workloads.json in place of study.json. Record the board trace during the
original run. Each comparison normalizes measured and reference energy
by the actual number of calls in each window. For ABBA and BAAB groups,
reference_floor compares the largest upper estimate for B with the
smallest lower estimate for A. A positive value means that the difference
survives the supplied uncertainty assumptions for that block. Check every
block, the timing and power states in workload_report, and the meter
calibration record before using any result. A sustained throttle signal
disqualifies an optimization even if both meters agree.

### Bind the independent meter report to a capture

Run reference_meter against the closed logger CSV and save its standard
output as reference.json in the same folder as workloads.json. The CLI
embeds SHA-256 digests of the exact study and CSV bytes. Preserve the
original files unchanged. The standalone gpu_energy_audit.qualification
command checks this binding and holds out blocks 2 and 3 when testing a
per-board correction. Keep the meter certificate and raw synchronized
log available for independent review. The acceptance limit must be
chosen before the measurements. The tool has no way to authenticate
a meter from a CSV alone.
