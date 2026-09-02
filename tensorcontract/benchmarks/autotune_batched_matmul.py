"""Autotune the narrow CUDA batched-matmul family and persist the result."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tensorcontract.autotune import (
    AutotuneCache,
    AutotuneError,
    BatchedMatmulAutotuner,
    CANONICAL_BATCHED_MATMUL_EQUATION,
    create_cuda_batched_matmul_registry,
    detect_torch_cuda_fingerprint,
    make_cuda_batched_matmul_runners,
)
from tensorcontract.kernels import KernelRequest
from tensorcontract.numerics import NumericalPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("benchmarks/results/autotune-cache.json"),
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--contracted", type=int, default=64)
    parser.add_argument("--columns", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--workspace-budget", type=int, default=64 * 1024 * 1024)
    arguments = parser.parse_args()

    try:
        import torch
        device = detect_torch_cuda_fingerprint()
    except (ImportError, OSError, AutotuneError) as error:
        print(f"CUDA autotuning unavailable: {error}")
        return

    generator = torch.Generator(device="cuda").manual_seed(20260819)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    left = torch.randn(
        (arguments.batch, arguments.rows, arguments.contracted),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    right = torch.randn(
        (arguments.batch, arguments.contracted, arguments.columns),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    reference = np.matmul(left.cpu().numpy(), right.cpu().numpy())
    runners = make_cuda_batched_matmul_runners(left, right)
    available = tuple(sorted({name.split("-", 1)[0] for name in runners}))
    request = KernelRequest(
        operation="contraction",
        dtype="float32",
        input_shapes=(tuple(left.shape), tuple(right.shape)),
        output_shape=(arguments.batch, arguments.rows, arguments.columns),
        layouts=("contiguous", "contiguous"),
        device_type="cuda",
        memory_budget_bytes=arguments.workspace_budget,
        numerical_policy=NumericalPolicy(
            storage_dtype="float32",
            accumulation_dtype="float32",
            maximum_relative_error=2e-5,
            maximum_absolute_error=2e-5,
            deterministic=False,
        ),
        metadata={"tf32_enabled": False},
        available_backends=available,
        backend_preference=available,
    )
    tuner = BatchedMatmulAutotuner(
        create_cuda_batched_matmul_registry(),
        AutotuneCache(arguments.cache),
        warmup=arguments.warmup,
        repeats=arguments.repeats,
    )
    report = tuner.tune(
        request,
        device=device,
        equation=CANONICAL_BATCHED_MATMUL_EQUATION,
        strides=(tuple(left.stride()), tuple(right.stride())),
        runners=runners,
        reference=reference,
    )
    print(f"cache_hit: {report.cache_hit}")
    print(f"tuning_key: {report.key_digest}")
    for measurement in report.measurements:
        if measurement.validated:
            print(
                f"{measurement.candidate_id}: "
                f"median={measurement.median_seconds:.9g}s "
                f"relative_error={measurement.relative_error:.3e}"
            )
        else:
            print(f"{measurement.candidate_id}: rejected ({measurement.rejection_reason})")
    print(report.reason)
    print(f"cache: {arguments.cache}")


if __name__ == "__main__":
    main()
