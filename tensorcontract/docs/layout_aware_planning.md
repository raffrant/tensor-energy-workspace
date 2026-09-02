# Layout-aware planning

Stage 12 adds a conservative joint order/layout search in
`src/tensorcontract/layout.py`. Its scope is intentionally limited to the
three-factor batched matrix chain:

```text
A[b,i,k] B[b,k,j] C[b,j,l] -> result[b,i,l]
```

This extends the repository's existing canonical batched-matmul family without
introducing a general tensor compiler.

## Represented layout information

`TensorLayout` records:

- `LayoutKind.CONTIGUOUS` or `LayoutKind.STRIDED`;
- physical index order;
- physical shape;
- element strides.

Contiguous descriptors are validated against canonical C-order strides.
`LayoutRequirement` records the final required physical index order and layout
kind. Stage 12 requires a contiguous final result.

## Joint candidates

`plan_batched_matrix_chain_layouts` enumerates both legal contraction orders:

```text
(A B) C
A (B C)
```

For each order it compares the backend-supported combinations of:

- preserving a contiguous intermediate across the adjacent contraction;
- materializing a contiguous intermediate transpose;
- retaining a zero-copy strided transpose and changing the next contraction's
  access/index order;
- materializing a required final-output permutation;
- fusing the final permutation into a contraction's output order.

NumPy and PyTorch `einsum` are recorded as supporting strided inputs and fused
output permutation. The existing custom Triton batched-matmul kernel requires
contiguous canonical inputs and output, so neither capability is claimed for
that backend.

Transpose traffic is estimated as source bytes read plus destination bytes
written. Contraction traffic includes logical input reads, intermediate
writes/reads, and final output writes. With a `HardwareProfile`, the report
also computes a conservative sum of compute, contraction-memory,
layout-memory, and kernel-launch times. These remain analytical estimates.

Uncalibrated strided access is never treated as free performance: although a
view moves zero bytes, candidates containing it rank after contiguous
alternatives until a measured model exists.

## Reproducible benchmark

```bash
PYTHONPATH=src python3 benchmarks/benchmark_layout_planning.py
```

The benchmark:

1. creates a fixed-seed NumPy matrix chain;
2. plans both contraction orders and layout actions;
3. compares an explicit `transpose(...).copy()` with fused output-index
   generation;
4. checks the fused result against a direct `numpy.einsum` reference;
5. reports measured medians separately from analytical byte estimates.

The small validation run in the Stage 12 environment selected
`right-first/preserve-intermediate/fuse-output-permutation`, reducing estimated
layout transformation traffic from 256 bytes to zero. Its measured fused path
was slower for that tiny workload, so this result establishes reduced
estimated movement—not a speedup.

## Limitations

- Only the exact three-input batched matrix-chain signature is accepted.
- Inputs require explicit, validated layout descriptors; the planner does not
  guess runtime strides.
- The report is an additive planning analysis and does not rewrite or execute
  the existing symbolic plan automatically.
- No layout-specific kernel latency calibration is available yet.
- No general permutation search, blocking, padding, distributed layout, or
  cross-device placement is implemented.

