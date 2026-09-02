# Fault-tolerant algorithm discovery

Stage 10 treats circuit discovery as a constrained scientific search. A
candidate must solve a defined task at a defined accuracy before its resource
vector can be compared with another candidate. Resource improvements are not,
by themselves, evidence of quantum advantage.

## Why T gates are costly

In many fault-tolerant architectures, Clifford operations can be implemented
more directly than non-Clifford T gates. T gates commonly consume distilled
magic states, so their cost depends on factory throughput, logical error rate,
code distance, routing, and the hardware cycle time.

T-count is the total number of T and T-dagger gates. T-depth is the number of
dependency-aware T layers: T gates on independent qubits may occupy one layer,
while T gates connected by a wire dependency must serialize. Low T-count does
not guarantee low runtime. A circuit can be limited by T-depth, two-qubit
routing, measurement latency, data dependencies, or insufficient factory
throughput.

TensorContract's fault-tolerance estimator is a configurable screening model. It
does not infer code distance and does not report physical energy without a
separate power model.

## Typed algorithm grammar

`AlgorithmGenome` is composed from typed `BlockSpec` objects rather than raw
gate strings. Initial blocks include:

- exact Clifford blocks;
- linear, ring, star, and problem-graph CX patterns;
- particle-number-preserving Givens rotations;
- small one- and two-body excitation templates;
- state-preparation-only QPE blocks;
- an explicitly disabled measurement/feed-forward interface.

Each genome has canonical JSON, a stable SHA-256 hash, explicit continuous
parameters, a task family, and metadata. Connectivity and synthesis budgets
are validated before candidates enter resource comparison.

## Exact and approximate transformations

Every `RewriteRule` declares one of three semantics:

- `exact_unitary`;
- `global_phase`;
- `task_approximate`.

Exact rules are validated with small-width unitary matrices up to global
phase. Approximate rules require a documented error bound and cannot enter the
exact-equivalence path. Numerical matrix distance from a small Qiskit
simulation is useful validation, but it is not a scalable certificate.

Qiskit 2.5.2 can apply Solovay--Kitaev approximation after exact structural
decomposition to `u` and `cx`. Its public API does not provide a reliable
per-circuit analytical error bound for this path. TensorContract therefore stores
the formal bound as `None`, records numerical distance only for small circuits,
and rejects the result from certified budget-feasible comparisons.

## Synthesis error budgets

`SynthesisBudget` limits approximation error, T-count, T-depth, total depth,
and ancillas. Unknown synthesis error is never silently replaced by the
numerical validation distance. Strict Clifford+T analysis also rejects
arbitrary rotations before transpilation because Qiskit may otherwise invoke
approximate discrete synthesis implicitly.

## Constrained Pareto optimization

Candidates are filtered in this order:

1. task correctness and output validation;
2. target accuracy;
3. synthesis and resource budgets;
4. Pareto dominance.

Default objectives minimize task error, uncertainty, T-count, T-depth,
two-qubit count, total depth, logical qubits, estimated physical qubits, and
estimated runtime. Only candidates with the same task identifier and accuracy
target are compared. Scalar scores are scheduling heuristics; the complete
objective vector and frontier remain the scientific output.

## QPE-oriented pathway

The toy pathway separates state preparation from controlled evolution. It can
control a small `SparsePauliOp` evolution, synthesize the resulting circuit,
and compare an initial state with an exact small-system reference. It omits a
phase register, repetition counts, scalable Hamiltonian simulation, error
correction, and end-to-end success accounting. It is therefore a subroutine
screen, not a scalable chemistry QPE estimate.

## Tensor-network-informed initialization

`DominantDeterminantInitializer` extracts the largest computational-basis
amplitude from a small MPS or dense state and prepares that determinant. This
preserves declared particle number and supplies a physically informed seed,
but discards all other amplitudes. It explicitly does not claim generic exact
MPS-to-circuit compilation. Future initializers can add orbital rotations or
certified MPS preparation while retaining the same genome contract.

## Before an advantage claim

A quantum-advantage claim requires a competitive comparison under the same
task, instance distribution, accuracy, confidence, and success criteria. The
comparison must include state preparation, shots or repetitions, error
correction, routing, queue and wall time, failure probability, classical
pre/post-processing, and strong classical baselines. Qiskit statevector and
finite-shot executions in Stage 10 are classical simulations.

Run the reproducible screening benchmark with:

```bash
python benchmarks/quantum_discovery/run_small_system_benchmarks.py \
  --output benchmarks/results/stage10
```

It writes CSV, Parquet, JSON metadata, four Pareto plots, and a Markdown report
containing all configured assumptions and limitations.
