# Kernel candidate registry

Stage 10 adds a backend-neutral decision record for contraction kernels in
`src/tensorcontract/kernels.py`. It filters declared candidates without
importing optional runtimes, executing a contraction, or performing
autotuning.

## Candidate and request contract

`KernelCandidate` records the operation family, backend, exact dtype,
supported input layouts and device types, workspace bytes, determinism claim,
and implementation metadata. `KernelRequest` records the corresponding
operation requirements plus live memory, optional memory budget, precision
policy, deterministic-mode requirement, explicitly available backends, and
backend preference.

The default registry describes the general contraction paths that exist now:

- `numpy.einsum` on CPU;
- `torch.einsum` on CPU or CUDA when the caller has established that the
  optional PyTorch backend and requested device are available.

Triton is not registered as a general contraction candidate. The repository's
current Triton path accepts only a narrow canonical rank-3 batched-matmul shape
under its own policy and approved-shape checks. Treating it as a general
candidate would overstate compatibility; its existing specialized selection
path remains unchanged.

Stage 17 adds a separate workload-specific registry returned by
`create_qec_trajectory_kernel_registry()`. It contains the measured fused
three-qubit QEC trajectory kernel and its eager PyTorch CUDA comparator. Its
explicit-opt-in, aggregate-output, shot-count, and block-size constraints are
checked by the same registry evaluation path. This does not make Triton a
general contraction candidate. See `docs/triton_measured_kernel.md`.

## Example

```python
from tensorcontract.kernels import KernelRequest, create_default_kernel_registry

request = KernelRequest.from_contraction(
    graph,
    "result",
    dtype="complex64",
    layouts=("contiguous", "contiguous"),
    device_type="cuda",
    available_backends=("torch",),  # established by the application
    backend_preference=("torch", "numpy"),
)

registry = create_default_kernel_registry()
valid = registry.valid_candidates(request)
selection = registry.select(request)
print([candidate.candidate_id for candidate in valid])
print(selection.reason)
```

Compatibility checks are conjunctive:

1. operation, declared backend availability, and device support;
2. exact dtype match and admission by `PrecisionPolicy`;
3. support for every requested input layout;
4. `live_memory_bytes + workspace_bytes <= memory_budget_bytes`, when set;
5. the candidate's determinism declaration when deterministic mode is
   required.

Selection ranks valid candidates by the caller's backend preference, then
workspace bytes, then stable candidate ID. The returned `KernelSelection`
contains evaluations for every candidate and a human-readable reason. This is
a deterministic policy decision, not a performance claim: no latency,
throughput, or device-profile measurement participates yet.

PyTorch is conservatively marked non-deterministic because determinism depends
on runtime, operation, and device configuration. A deterministic CUDA request
therefore fails safely until a separately validated deterministic candidate is
available.
