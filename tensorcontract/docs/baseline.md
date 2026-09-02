# TensorContract check baseline

This baseline was collected on 2026-08-19 at commit
`ffd288b37ff4f3c16d93695943f4b51c725edb81`. The working tree contained only
the documentation changes described in `docs/current_state.md` and
`docs/engineering_baseline.md`; no implementation was changed to obtain these
results.

## Environment

| Item | Observed value |
| --- | --- |
| Platform | Linux 6.18.33.2 under WSL2, x86-64 |
| Core interpreter | `/usr/bin/python3`, Python 3.10.12 |
| Core packages | NumPy 1.26.4, SymPy 1.13.1, pytest 8.1.1 |
| Optional discovery interpreter | `/home/raf/adap/.venv-afqmc-gpu/bin/python`, Python 3.10.12 |
| Optional discovery packages | Qiskit 2.5.2, pytest 9.1.1 |
| PyTorch | 2.4.1+cu121, built for CUDA 12.1 |
| CUDA availability | Unavailable: PyTorch reported zero usable devices and NVML reported that GPU access is blocked by the operating system |

## Check results

| Check | Command | Result | Classification / note |
| --- | --- | --- | --- |
| Formatter and lint | Configuration inspection: `find` for formatter/linter configuration plus `rg` over `pyproject.toml`, CI, and repository documentation | Not configured | No Black, Ruff, Flake8, isort, Pylint, pre-commit, or equivalent project command/configuration is present. No arbitrary formatter was substituted. |
| Static type checking | Configuration inspection for mypy, Pyright, and other type-check commands | Not configured | No static type-checker dependency, configuration, or CI command is present. No arbitrary checker was substituted. |
| Diff whitespace validation | `git diff --check` | Passed | Repository hygiene check only; this is not presented as a formatter or linter. |
| Core unit and functional tests | `PYTHONPATH=src /usr/bin/python3 -m pytest -o addopts='' -ra` | Passed: 240 passed, 29 skipped in 9.52 s | The 29 skips were expected optional-dependency/CUDA skips: one Qiskit discovery module, 27 CUDA/Triton cases, and one CUDA PyTorch case. CPU fallback behavior within the GPU-related modules was exercised and passed. |
| Dedicated integration-test target | Search of `pyproject.toml`, `.github/workflows/tests.yml`, and test markers | Not configured | There is no `integration` marker, directory, or separate integration command. Existing functional tests remain part of the core suite. |
| CI reference smoke path | `PYTHONPATH=src /usr/bin/python3 examples/repetition_decode.py` | Passed | The tensor probabilities matched exhaustive enumeration, `Exact verification: True`, and all four syndromes were verified. This is the end-to-end example run by core CI. |
| Optional Qiskit discovery tests | `PYTHONPATH=src /home/raf/adap/.venv-afqmc-gpu/bin/python -m pytest -o addopts='' -ra tests/quantum/discovery` | Passed: 18 passed in 3.21 s | CPU-only classical Qiskit simulation; not a quantum-hardware or GPU result. |
| Smallest exact CPU benchmark | `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src /usr/bin/python3 benchmarks/benchmark_three_qubit_reference.py` | Completed | Eight-pattern exact reference: probability table 14.736 us/call; all-syndrome decode 170.221 us/call; exact diagnostics 328.579 us/call. Both reported normalization errors were `0.000e+00`. These are local timings, not regression thresholds. |
| GPU availability probe | `PYTHONPATH=src /usr/bin/python3` importing `available_backends`, `is_gpu_available`, and PyTorch; then `nvidia-smi` | GPU unavailable | **Environment/dependency issue:** optional packages were importable (`numpy`, `torch`, `triton`), but `is_gpu_available()` and `torch.cuda.is_available()` were false, the device count was zero, and `nvidia-smi` failed because WSL blocked GPU/NVML access. |
| Hardware-only GPU tests and benchmarks | Not run after the failed availability probe | Not applicable | Required by policy: GPU checks run only on a supported environment. Pytest reported the corresponding hardware tests as skipped rather than passing them as GPU executions. |

## Minimal correctness baseline

The repository already contains a deterministic small-contraction example in
`examples/symbolic_numpy_execution.py` and a corresponding matrix-contraction
test in
`tests/test_symbolic_ir.py::test_matrix_multiplication_matches_numpy`. They
were reused; no new test, benchmark, or framework was added.

The example constructs two dense tensors from the SymPy expressions
`2*inner + row + 1` and `column*inner + 1`, evaluated on `row = 0..1`,
`inner = 0..2`, and `column = 0..3`. It contracts the shared `inner` index:

```text
left(row, inner), shape (2, 3)
right(inner, column), shape (3, 4)
                  -> result(row, column), shape (2, 4)
```

| Field | Baseline value |
| --- | --- |
| Input description | Deterministic dense `(2, 3) x (3, 4)` matrix contraction over an extent-three shared index |
| Backend | `NumPyBackend` (`numpy`, eager execution) |
| Dtype | `float64` for both inputs and output |
| Output shape | `(2, 4)` |
| Output | `[[9, 22, 35, 48], [12, 28, 44, 60]]` |
| Trusted reference | `numpy.einsum("ri,ic->rc", left, right)` |
| Relative error | `0.000e+00`, using `norm(result - reference) / norm(reference)` |
| Runtime | Median 22.383 us over 1,000 measured calls after 100 warmups, with BLAS thread counts fixed to one |
| Runtime scope | Graph validation, input binding, eager dispatch, and contraction; the tensor is too small for this to represent kernel throughput |
| Peak memory | Not reported: `NumPyBackend` has no peak-memory instrumentation |

The directly reusable commands also passed:

```bash
PYTHONPATH=src /usr/bin/python3 examples/symbolic_numpy_execution.py
PYTHONPATH=src /usr/bin/python3 -m pytest -o addopts='' -q \
  tests/test_symbolic_ir.py::test_matrix_multiplication_matches_numpy
```

The example printed `matches NumPy reference: True`; the targeted test passed
in 0.34 seconds. The runtime above is a local point measurement and is not a
performance acceptance threshold.

## Benchmark output

The exact CPU benchmark used fixed BLAS thread counts and reported:

```text
Three-qubit exact CPU reference; no compilation
parameters: p=0.17 rho=0.23; 9 rounds x 1000 calls
probability_table_us=14.736
decode_all_syndromes_us=170.221
exact_diagnostics_us=328.579
logical_error_rate=0.271511960000
probability_normalization_error=0.000e+00
syndrome_normalization_error=0.000e+00
```

The values are a point-in-time local measurement. The benchmark has no
configured pass/fail performance threshold, so this run establishes a timing
baseline but does not prove an optimization or regression.

## Failure classification

No stale test, correctness bug, performance failure, or documentation or
packaging failure was observed. The only failed command was `nvidia-smi`, and
the associated CUDA probe was negative; both are classified as an
**environment/dependency issue** because GPU access is blocked by the host
operating environment. Optional GPU test skips have the same environmental
cause and are not counted as passing GPU coverage.

The absence of configured formatter, lint, type-check, and dedicated
integration commands is recorded as a tooling gap, not as a check failure.
