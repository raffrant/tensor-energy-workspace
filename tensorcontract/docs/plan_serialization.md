# Stable plan serialization and explainability

Stage 05 persists the existing `SymbolicExecutionPlan` together with the
compilation context that is not intrinsic to its operation graph. Saving or
inspecting a plan never executes it.

## Reproducible example

From the repository root:

```bash
PYTHONPATH=src python3 examples/symbolic_numpy_execution.py \
  --plan compiled-plan.json
```

The command writes canonical, readable JSON and prints an explanation. It does
not create an execution trace unless `--trace` is also supplied.

The programmatic interface is:

```python
from tensorcontract.symbolics import CompiledPlanArtifact

artifact = CompiledPlanArtifact.from_plan(
    plan,
    selected_backend="numpy",
    backend_selection_reason="NumPy is the configured correctness backend",
    layouts={"left": "c-contiguous", "right": "c-contiguous"},
    dtype_policy={
        "policy": "fixed-width",
        "precision_bytes": 8,
        "dtype": "float64",
    },
    memory_budget_bytes=None,
    numerical_tolerance=1e-7,
    device_metadata={"device": "cpu"},
)
artifact.write_json("compiled-plan.json")

loaded = CompiledPlanArtifact.read_json("compiled-plan.json")
print(loaded.stable_hash)
print(loaded.explain())
print(artifact.compare(loaded))
```

`compare` reports hash, contraction-order, backend, precision-policy, cost,
budget, tolerance, layout, and slicing differences without executing either
plan.

## Stable schema

Every document has:

- `schema_name = "tensorcontract.symbolic_execution_plan"`;
- `schema_version = 1` for JSON compatibility;
- `plan_version = "1.0"` for compiled-plan semantics;
- `stable_hash`, a SHA-256 digest of the complete canonical payload excluding
  the hash field itself.

The hash covers machine/software metadata as well as planner decisions. Two
artifacts therefore have the same hash only when all persisted inputs,
assumptions, and decisions agree. Loading rejects unknown schema versions and
content whose hash has been altered.

The payload records:

| Section | Recorded information |
| --- | --- |
| `input_network_metadata`, `graph` | Source metadata and the complete lowered fixed-shape IR. |
| `contraction_order`, `steps` | Ordered operations, dependencies, shapes, indices, and per-step estimates. |
| `planner` | Strategy, fallback, selection reason, constraints, and planner metadata. |
| `slicing_decisions` | Explicit decisions supplied by a slicing stage; currently empty because the planner has no general slicer. |
| `layouts` | Recorded layout for every input/intermediate; unknown layouts remain `"unknown"`. |
| `dtype_precision_policy` | Precision width and caller-recorded dtype policy. |
| `selected_backend` | Backend name and the recorded reason it was selected. |
| `estimated_costs` | The Stage 04 aggregate analytical cost model. |
| `memory_budget_bytes`, `numerical_tolerance` | Explicit caller-recorded compilation constraints, or `null` when not configured. The planner's separate element limit remains under `planner`. |
| `device_profile`, `device_metadata`, `software_metadata` | Hardware assumptions and reproducibility metadata. |
| `value_provenance` | Explicit separation between estimated and measured quantities. |

Metadata must contain deterministic JSON values: strings, finite numbers,
booleans, nulls, lists/tuples, and string-keyed mappings. Unsupported Python
objects are rejected rather than serialized with unstable `repr` output.

## Explanation report

`CompiledPlanArtifact.explain()` answers:

- why the deterministic order was selected and whether fallback occurred;
- which step dominates modeled runtime, or FLOPs when runtime is unknown;
- which step dominates estimated logical live memory;
- whether slicing occurred and which memory budget was recorded;
- which backend was selected and the caller-recorded reason;
- which values are analytical estimates and that measured values exist only
  in a separate `ExecutionTrace` after execution.

When `SymbolicPlannerOptions.numerical_policy` is configured, the artifact also
serializes storage and accumulation dtypes, error bounds, determinism, TF32
permission, and any candidate rejection log supplied at compilation. The
explanation prints these constraints and decisions; they participate in the
stable plan hash. See `docs/numerical_policy.md`.

The current planner has no general slicing pass or automatic backend selector.
The artifact records these facts explicitly: it does not invent slicing
decisions or backend rationale. The serialized plan contains analytical costs
but no runtime measurements, physical allocator observations, or profiler
results.
