# Analytical contraction cost model

TensorContract attaches an inspectable analytical report to every contraction
in the primary `ContractionPlan` API and every lowered operation in a
`SymbolicExecutionPlan`. The report is a backend-neutral planning signal. It
does not replace the measured durations and logical allocation events in an
execution trace.

> **Estimated value != measured value.** Shape-derived traffic, logical kernel
> count, and roofline runtime are model outputs. They are not hardware-profiler
> observations, allocator peaks, or promises about performance on a GPU.

## API

`plan_contraction` retains the existing `ContractionStep` and `ContractionPlan`
types and adds the analytical fields directly to them. Its existing
`HardwareProfile` supplies the compute rate, memory bandwidth, and optional
logical-kernel launch overhead used by the runtime signal. The concrete tensor
IR has no placement or layout metadata, so transfer traffic remains `None` and
layout traffic is zero rather than guessed.

`plan_symbolic_contractions` returns a plan whose `steps` contain one
`SymbolicPlanStep` per lowered operation. Each symbolic step reports:

- `estimated_flops`;
- `estimated_input_bytes_read` and `estimated_output_bytes_written`;
- `estimated_temporary_bytes`;
- `arithmetic_intensity` in FLOPs per byte of input/output traffic;
- `estimated_peak_live_memory_bytes`;
- `estimated_kernel_count`;
- `estimated_host_device_transfer_bytes`;
- `estimated_layout_transformation_bytes` and, when possible, seconds;
- `estimated_runtime_seconds` when a complete explicit device profile exists.

`plan.cost` is the corresponding `SymbolicPlanCost` aggregate. The stable
`plan.debug_string()` output exposes the same values for inspection. The
primary `ContractionPlan.report()` provides its corresponding readable report.
When a symbolic plan is executed with `execute_with_trace`, the aggregate
planning estimates are copied into trace metadata next to separately measured
event durations.

```python
from tensorcontract import HardwareProfile
from tensorcontract.symbolics import SymbolicPlannerOptions, plan_symbolic_contractions

profile = HardwareProfile(
    name="documented-device-profile",
    device="cuda:0",
    peak_flops_s=15e12,
    bandwidth_bytes_s=500e9,
    host_device_bandwidth_bytes_s=24e9,
    kernel_launch_overhead_s=5e-6,
)
options = SymbolicPlannerOptions(
    precision_bytes=4,
    device_profile=profile,
    input_device="cpu",
    output_device="cpu",
)
plan = plan_symbolic_contractions(graph, options)
print(plan.debug_string())
```

The example rates above are illustrative inputs, not measured specifications
for a particular GPU. Applications should construct profiles from their own
documented or measured assumptions.

## Formulas and boundaries

For a pairwise contraction, FLOPs are the product of the dimensions in the
union of both input index sets. This follows the repository's existing
multiply-accumulate convention of one FLOP per contracted multiply/add unit.
Other symbolic operations retain their existing shape-based conventions.

For each operation:

```text
input bytes  = sum(input elements) * precision_bytes
output bytes = output elements * precision_bytes
intensity    = FLOPs / (input bytes + output bytes)
```

Temporary bytes are the bytes needed to materialize a non-final intermediate
output. They do not estimate hidden library workspace, allocator padding,
caches, or backend fusion. Peak live memory follows the planner's deterministic
logical liveness: all declared inputs begin live, an output is added, and a
dependency is released after its final use. It is therefore not measured peak
resident memory.

Kernel count is one logical kernel per current symbolic operation. A backend
may fuse an operation, issue several physical kernels, or use a library with
internal launches. The model deliberately does not guess those details.

Layout-transformation traffic is reported only for an explicit
`TransposeNode`, as its input plus output bytes. No layout penalty is invented
for a contraction when the IR does not state that a transformation occurs.

Host/device transfers are estimated only when a device profile is supplied.
If `input_device` or `output_device` is omitted, that boundary is assumed to be
resident on the profile's execution device. With explicit differing devices,
each original input is counted on first use and a final output is counted once.
This is a residency assumption, not runtime instrumentation.

## Runtime estimate

When `HardwareProfile` supplies compute rate and memory bandwidth, the
per-step model uses a simple roofline-style lower-bound signal:

```text
compute time = FLOPs / peak FLOPs per second
memory time  = (input bytes + output bytes) / memory bandwidth
layout time  = layout bytes / layout bandwidth
runtime      = max(compute time, memory time, layout time)
               + transfer time
               + logical kernel count * launch overhead
```

Transfer time requires an explicit host/device bandwidth whenever transfer
bytes are nonzero. If that bandwidth is missing, runtime remains `None` rather
than silently assuming one. Without a device profile, transfer bytes, layout
time, and runtime are also `None` where assumptions would otherwise be needed.

The formula omits occupancy, cache behavior, tensor-core eligibility, kernel
selection, contention, synchronization, fusion, and nonlinear size effects.
It is suitable for comparing plans under the same declared assumptions, not
for claiming accurate runtime on every device. Use the execution trace for
measurements and compare estimates with measured events before tuning planner
or backend behavior.

Stage 09 additionally accepts a versioned `DeviceCalibrationProfile`. An exact
measured operation/dtype/shape/stride/layout match is labeled `calibrated`;
all other profile-based predictions are labeled `analytical-fallback`. See
`docs/device_profile_calibration.md` for generation and matching rules.
