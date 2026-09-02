# Stage 18: precision policy and numerical constraints

`NumericalPolicy` makes storage precision, accumulation precision, error bounds,
TF32 permission, and determinism explicit scientific constraints:

```python
from tensorcontract import NumericalPolicy
from tensorcontract.symbolics import SymbolicPlannerOptions, plan_symbolic_contractions

policy = NumericalPolicy(
    storage_dtype="complex64",
    accumulation_dtype="complex128",
    maximum_relative_error=1e-6,
    deterministic=True,
)
plan = plan_symbolic_contractions(
    graph,
    SymbolicPlannerOptions(
        precision_bytes=policy.storage_bytes,
        numerical_policy=policy,
    ),
)
print(plan.debug_string())
```

The default policy uses complex64 storage with complex128 accumulation. It does
not enable FP16, bfloat16, or TF32. Reduced storage must be named explicitly,
and TF32 requires `allow_tf32=True`. Declaring reduced precision does not prove
it acceptable: candidate output must still satisfy the configured bounds.

## Validation metrics

`assess_numerical_output()` always reports relative L2 tensor error, maximum
absolute error, and relative norm drift. A workload can additionally require:

- observable absolute error through `maximum_observable_error`;
- state fidelity error through `maximum_fidelity_error`;
- exact repeatability across supplied execution-order outputs when
  `deterministic=True`.

Metrics whose bounds are configured are enforced. Observable validation fails
if the policy requires it but the workload does not supply observable values.
Fidelity validation reports undefined rather than inventing a value for a
zero-norm state.

## Candidate selection

`KernelRequest.numerical_policy` is evaluated before measurement. A candidate
is rejected when:

- its storage dtype differs from the declared storage dtype;
- it does not declare the required accumulation dtype;
- deterministic execution is required but not established;
- TF32 is forbidden and the CUDA execution configuration does not explicitly
  disable it;
- preflight output exceeds a configured numerical bound.

The measured autotuner never times a candidate that fails a static constraint
or preflight validation. This means a faster candidate can lose to a slower,
accurate candidate. The rejection metric and threshold appear in the tuning
report. `CompiledPlanArtifact.from_plan(..., numerical_decisions=...)` stores
those decisions in stable JSON and reproduces them in `explain()`.

The CUDA batched-matmul benchmark explicitly disables TF32 and uses a float32
storage/accumulation policy:

```bash
PYTHONPATH=src /usr/bin/python3 benchmarks/autotune_batched_matmul.py \
  --warmup 5 --repeats 20
```

The benchmark still requires numerical validation before timing. CUDA
determinism remains conservative: candidates marked runtime-dependent are
rejected when `deterministic=True` rather than being treated as proven.

## Limitations

- Accumulation dtype is a declared candidate contract; TensorContract does not
  inspect generated machine instructions as a scalable certificate.
- A CUDA request that records `tf32_enabled=False` is responsible for applying
  the corresponding backend setting; the benchmark does so explicitly.
- Relative tensor error uses a trusted reference and therefore belongs to
  validation, not analytical planning.
- Reproducibility across execution orders is measured only when alternate
  outputs are supplied.
- Observable and fidelity checks are workload-level metrics and are not
  inferred from an arbitrary tensor contraction.
