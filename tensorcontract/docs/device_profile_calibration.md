# Device profiles and calibration

Stage 09 replaces unlabeled generic timing assumptions with a versioned device
profile that can contain measured CUDA calibration points or explicitly
uncalibrated analytical records. It does not hard-code an RTX 4060 or any other
GPU model.

## Generate a profile

```bash
PYTHONPATH=src python3 benchmarks/calibrate_device_profile.py \
  --output benchmarks/results/device-profile.json \
  --dtype float32
```

The command lazily imports PyTorch and uses CUDA only when
`torch.cuda.is_available()` succeeds. Otherwise it writes an
`analytical-only` profile with null measured fields and records the reason CUDA
calibration was unavailable. Force that reproducible CPU-safe path with:

```bash
PYTHONPATH=src python3 benchmarks/calibrate_device_profile.py \
  --analytical-only \
  --output benchmarks/results/device-profile-analytical.json
```

The implementation environment used for Stage 09 reported
`torch.cuda.is_available() == False`, so no RTX 4060 measurement is claimed in
the repository. Run the first command in the CUDA-enabled environment attached
to the laptop GPU to generate its measured profile.

## Format

`DeviceCalibrationProfile` uses schema
`tensorcontract.device_profile`, schema version 1, profile version 1.0, and a
SHA-256 hash over the canonical content. It stores:

- GPU name and compute capability, or null when CUDA is unavailable;
- CUDA and library versions;
- generation mode and timestamp;
- an explicit fallback `HardwareProfile`;
- one or more `CalibrationRecord` values containing operation family, dtype,
  input/output shapes, element strides, median measured latency, logical
  measured bandwidth, sample count, and benchmark timestamp.

Profiles support `to_json`, `from_json`, `write_json`, and `read_json`.
Unknown schema versions and modified content hashes are rejected.

Analytical-only records use `measured_latency_seconds = null`,
`measured_bandwidth_bytes_per_second = null`, and `sample_count = 0`. Their
`analytical_latency_seconds` comes from the Stage 04 roofline-style fallback
rates and is not relabeled as a measurement.

## CUDA measurement method

The initial representative operation family is dense matrix contraction with
default `(m, k, n)` sizes 64, 128, and 256. PyTorch creates contiguous tensors
on `cuda:0`, performs warmups, synchronizes around every timed sample, and
stores the median latency. Logical bandwidth is

```text
(left bytes + right bytes + output bytes) / measured latency
```

It is an achieved traffic ratio for this benchmark definition, not a hardware
DRAM-bandwidth specification. FLOPs use TensorContract's existing
multiply-accumulate convention so profiles remain consistent with Stage 04.

## Planner consumption and provenance

Pass the loaded profile through the existing symbolic planner option:

```python
from tensorcontract.device_profile import DeviceCalibrationProfile
from tensorcontract.symbolics import SymbolicPlannerOptions, plan_symbolic_contractions

profile = DeviceCalibrationProfile.read_json("device-profile.json")
plan = plan_symbolic_contractions(
    graph,
    SymbolicPlannerOptions(precision_bytes=4, device_profile=profile),
)
print(plan.steps[0].runtime_prediction_source)
print(plan.cost.estimated_runtime_seconds)
```

A step is labeled `calibrated` only when operation family, inferred dtype,
all input/output shapes, and contiguous element strides exactly match a
measured record. Because the fixed-shape symbolic IR does not carry runtime
bindings, every involved tensor and operation must also declare
`metadata={"layout": "c-contiguous"}`. Unknown layout, shape, stride, dtype, or
operation-family matches use the profile's rates and are labeled
`analytical-fallback`.

A plain `HardwareProfile` remains supported and is labeled `analytical`.
Plans without a profile keep runtime and provenance unset. Mixed plans report
`mixed-calibrated-and-analytical`. The prediction source and calibration
record ID are serialized with Stage 05 plans, while Stage 02 traces copy the
aggregate prediction source alongside—not in place of—measured event duration.

Calibration is interpolation-free in this stage: a nearby shape is not treated
as measured. The model also does not account for thermal state, power limits,
clock variation, concurrent workloads, library algorithm changes, tensor-core
eligibility, or host/device transfers unless those are separately configured.

## Plan-energy profile

GPU Watt Watcher is the optional producer. From its sibling checkout, run:

```bash
cd ../gpu-watt-watcher
python3 -m gpu_energy_bench.tensorcontract_calibration \
  --output profiles/tensorcontract-energy-v1.json \
  --raw-output profiles/tensorcontract-energy-raw-v1.json
```

It executes real TensorContract networks and candidate plans, fits nonnegative
joules/FLOP, joules/byte, and joules/launch coefficients, and evaluates them
on held-out networks. TensorContract itself imports neither GPU Watt Watcher
nor NVML and consumes only the versioned JSON profile.

Load the profile and opt into energy-based contraction planning explicitly:

```python
from tensorcontract.energy_calibration import EnergyProfile
from tensorcontract.planner import PlanConstraints, plan_contraction

profile = EnergyProfile.read_json(
    "../gpu-watt-watcher/profiles/tensorcontract-energy-v1.json",
    backend="torch",
    dtype="float32",
)
result = plan_contraction(network, PlanConstraints(
    energy_objective=True,
    energy_profile=profile,
    backend="torch",
    dtype="float32",
))
print(result.selected.estimated_energy_joules, "J")
print(result.selected.energy_profile_id)
```

Correctness and memory limits remain hard constraints. Omitting the profile
and objective preserves the original plan enumeration and selection exactly.
NVML measures NVIDIA GPU board energy, not CPU, display, PSU-loss, or complete
whole-system energy. Coefficients are local empirical estimates and should be
recalibrated after material hardware, driver, library, or workload changes.
