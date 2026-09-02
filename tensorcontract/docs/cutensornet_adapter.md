# Optional cuTensorNet adapter

Stage 16 adds a thin, optional adapter from TensorContract's symbolic IR to
NVIDIA cuTensorNet. TensorContract continues to own graph validation, pairwise
planning, analytical estimates, and the backend-neutral execution trace. The
adapter delegates contractions to the public `cuquantum.contract` API.

The supported operation set is intentionally narrow: a graph may contain
`ContractionNode` operations only. Transpose, elementwise, reduction, sparse,
distributed, and gradient-aware execution are rejected explicitly. NumPy,
CuPy, and PyTorch operands supported by the installed cuQuantum release may be
passed without an unconditional dependency on either CuPy or PyTorch.

Install the CUDA 12 optional dependency and verify the runtime:

```bash
python3 -m pip install -e '.[cutensornet,torch]'
nvidia-smi
python3 -c 'import torch; print(torch.cuda.is_available())'
```

Use the backend without importing cuQuantum from the core package:

```python
from tensorcontract.backends import get_backend

backend = get_backend(
    "cutensornet",
    device_id=0,
    memory_limit="1 GiB",
    blocking=True,
)
result = backend.execute(graph, bindings)
```

`optimizer_reports` exposes cuTensorNet's path, sliced modes, slice count,
optimized FLOP estimate, and largest-intermediate estimate after execution.
The same fields are stored on operation events when an `ExecutionTrace` is
used. The configured memory limit is recorded. The high-level API does not
expose actual workspace allocation, so `cutensornet_workspace_bytes` remains
`null`; this is not replaced with a guessed value.

Use `blocking=True` for measured traces. With `blocking=False`, event duration
is explicitly labeled `host_submission_only` and must not be interpreted as
GPU kernel duration.

Compare a TensorContract pairwise plan executed by PyTorch CUDA with
cuTensorNet's optimizer on the same contraction and validate both results:

```bash
PYTHONPATH=src python3 benchmarks/benchmark_cutensornet.py \
  --size 128 --warmup 3 --repeats 10 --memory-limit '1 GiB' \
  --trace benchmarks/results/cutensornet-trace.json
```

The benchmark gives both paths the same resident PyTorch CUDA tensors, dtype,
warm-up count, synchronization boundary, and numerical tolerance. cuTensorNet
also receives the configured workspace limit. Framework dispatch and optimizer
behavior still differ, so this is a narrow reference comparison, not evidence
that either planner is generally faster.

The adapter was developed against `cuquantum-python-cu12` 25.3.0. It uses only
the documented high-level `contract(..., return_info=True)` interface and the
portable fields on `OptimizerInfo`; it does not duplicate optimizer internals.
