# Stage 20: profile-guided replanning

Stage 20 closes a conservative feedback loop around the existing symbolic
planner. It does not introduce another contraction planner, machine learning,
or unconstrained exploration. It compares only the existing deterministic
`greedy` and `input-order` strategies.

```text
initial plan
  → traced, validated measurements
  → largest prediction error / dominant operation
  → versioned candidate cache update
  → alternate existing plan
  → evidence threshold
  → traced validation and timing
  → retain the measured better valid plan
```

## API

```python
from tensorcontract.backends import get_backend
from tensorcontract.profile_guided import (
    ProfileGuidedCache,
    ProfileGuidedPolicy,
    ProfileGuidedReplanner,
)
from tensorcontract.symbolics import SymbolicPlannerOptions

controller = ProfileGuidedReplanner(
    get_backend("numpy"),
    options=SymbolicPlannerOptions(
        strategy="input-order",
        precision_bytes=8,
        device_profile=device_profile,
        numerical_policy=numerical_policy,
    ),
    policy=ProfileGuidedPolicy(
        warmup=1,
        repeats=5,
        minimum_expected_relative_improvement=0.05,
        minimum_measured_relative_improvement=0.02,
        memory_budget_bytes=1_000_000,
    ),
    cache=ProfileGuidedCache("profiles/profile-guided.json"),
)

result = controller.run(
    graph,
    bindings,
    reference=trusted_reference,
    reference_name="numpy reference",
)
result.write_json("profiles/profile-guided-report.json")
print(result.reason)
```

The reference is mandatory. The initial and candidate plans run against the
same bindings, reference, backend, numerical policy, intermediate-size limit,
and memory budget. A candidate that fails validation is rejected rather than
timed as a valid alternative.

## Decision policy

The loop always compiles and measures the configured initial strategy. It then
stores a validated whole-plan observation in `ProfileGuidedCache` and finds
the trace operation with either:

1. the largest absolute error between measured and predicted duration; or
2. the longest measured duration when no prediction exists.

The alternate strategy is compiled but not automatically executed. It is
eligible for measurement only when one of these signals predicts at least
`minimum_expected_relative_improvement`:

- a validated cached measurement for the exact alternate plan; or
- runtime estimates from the configured device profile or hardware profile.

With neither signal, replanning stops and records that evidence was
insufficient. This prevents blind exploration. If measured, the alternate is
retained only when its median operation time improves by at least
`minimum_measured_relative_improvement`. Otherwise the original plan remains
selected, even if the analytical model preferred the alternate.

## Cache identity

The versioned JSON cache key covers:

- graph indices, shapes, operations, and binding shapes/strides;
- dtype and device;
- backend;
- CPU platform or CUDA GPU model and compute capability;
- NumPy, PyTorch, CUDA, and Triton versions where relevant;
- device-profile identity;
- precision, numerical policy, memory budget, and intermediate limit;
- exact plan operation order.

Tensor values are deliberately not hashed. Every candidate is therefore
revalidated against the current reference before it can replace the initial
plan. Cache corruption or a mismatched cache key raises an explicit error.

## Measurement and reporting

Each repeat uses the stable Stage 02 execution trace. The plan measurement is
the sum of traced operation durations; setup, report serialization, and
planner time are not folded into kernel execution. PyTorch CUDA traces already
place synchronization boundaries around operations. A representative trace
nearest the median is persisted in the report.

`ProfileGuidedResult` records:

- initial and candidate plan signatures;
- prediction provenance and expected improvement;
- all timing samples and medians;
- the dominant prediction error or bottleneck;
- numerical validation records;
- estimated peak memory;
- whether replanning was attempted;
- the measured improvement;
- the selected strategy and human-readable reason.

Use the CPU-only regression tests as a deterministic demonstration:

```bash
PYTHONPATH=src python3 -m pytest -q tests/test_profile_guided_replanning.py
```

Or run the small persistent-cache example twice:

```bash
PYTHONPATH=src python3 examples/profile_guided_replanning.py
PYTHONPATH=src python3 examples/profile_guided_replanning.py
```

The first run is screened by the configured transparent hardware model and
stores both measured plans. The second run uses the exact cached candidate as
its expectation source, then measures and validates it again before selection.

The tests include an adverse backend where the model predicts that `greedy`
will win but measured execution makes it slower. The controller correctly
keeps `input-order` and records why.

## Limitations

- Only the existing `greedy` and `input-order` symbolic strategies are
  compared.
- This stage updates a candidate measurement cache. It does not rewrite the
  immutable Stage 09 device profile or claim that one trace is a general GPU
  calibration.
- Plan timing is operation-only, not end-to-end wall time.
- No statistical significance test is claimed; users control repeat counts
  and conservative thresholds.
- Input data-dependent performance is not encoded in the cache key, so every
  proposed candidate is re-executed and revalidated.
- A runtime estimate is a screening signal, not measured ground truth.
