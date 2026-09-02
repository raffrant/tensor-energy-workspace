"""Progressive PyTorch experiments for GPU latency, movement, and energy."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from gpu_energy_bench.telemetry import TelemetrySampler


@dataclass
class Result:
    experiment: str
    variant: str
    elapsed_s: float
    latency_us: float
    operations: float
    minimum_bytes: float
    arithmetic_intensity: float
    gops_s: float
    bandwidth_gbps: float
    energy_j: float | None
    joules_per_gb: float | None
    avg_power_w: float | None
    telemetry_samples: int
    correct: bool
    notes: str = ""


def timed(
    experiment: str,
    variant: str,
    operation: Callable[[], torch.Tensor],
    golden: Callable[[torch.Tensor], bool],
    operations: float,
    minimum_bytes: float,
    repetitions: int,
    warmup: int,
    gpu: int,
    interval: float,
    notes: str = "",
) -> Result:
    for _ in range(warmup):
        output = operation()
    torch.cuda.synchronize()

    sampler = TelemetrySampler(index=gpu, interval_s=interval)
    sampler.start()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        output = operation()
    end.record()
    end.synchronize()
    sampler.stop()

    elapsed = start.elapsed_time(end) / 1000.0
    total_ops = operations * repetitions
    total_bytes = minimum_bytes * repetitions
    energy_valid = len(sampler.samples) >= 2
    energy = sampler.energy_joules() if energy_valid else None
    gb = total_bytes / 1e9
    return Result(
        experiment=experiment,
        variant=variant,
        elapsed_s=elapsed,
        latency_us=elapsed / repetitions * 1e6,
        operations=total_ops,
        minimum_bytes=total_bytes,
        arithmetic_intensity=operations / minimum_bytes if minimum_bytes else math.inf,
        gops_s=total_ops / elapsed / 1e9 if elapsed else 0.0,
        bandwidth_gbps=gb / elapsed if elapsed else 0.0,
        energy_j=energy,
        joules_per_gb=energy / gb if energy is not None and gb else None,
        avg_power_w=sampler.avg_power_w() if energy_valid else None,
        telemetry_samples=len(sampler.samples),
        correct=golden(output),
        notes=notes,
    )


def experiments(size: int, repetitions: int, warmup: int, gpu: int,
                interval: float) -> dict[str, Callable[[], list[Result]]]:
    device = torch.device(f"cuda:{gpu}")
    element_bytes = 4

    def copy_test():
        source = torch.arange(size, device=device, dtype=torch.float32)
        output = torch.empty_like(source)
        return [timed(
            "copy", "contiguous", lambda: output.copy_(source),
            lambda result: bool(torch.equal(result[:4096], source[:4096])),
            0, 2 * size * element_bytes, repetitions, warmup, gpu, interval,
            "One read and one write.",
        )]

    def stride_test():
        source = torch.arange(size, device=device, dtype=torch.float32)
        rows = []
        for stride in (1, 4, 16, 64):
            view = source[::stride]
            output = torch.empty_like(view)
            rows.append(timed(
                "stride", f"stride_{stride}", lambda v=view, o=output: o.copy_(v),
                lambda result, v=view: bool(torch.equal(result[:4096], v[:4096])),
                0, 2 * view.numel() * element_bytes,
                repetitions, warmup, gpu, interval,
                "Reports useful bytes; physical cache-line traffic can be higher.",
            ))
        return rows

    def fusion_test():
        a = torch.linspace(0, 1, size, device=device)
        b = torch.linspace(1, 2, size, device=device)
        c = torch.linspace(2, 3, size, device=device)
        eager = lambda: a + b * c
        rows = [timed(
            "fusion", "eager_two_kernels", eager,
            lambda result: bool(torch.allclose(result[:4096], eager()[:4096])),
            2 * size, 6 * size * element_bytes, repetitions, warmup,
            gpu, interval, "Includes an intermediate tensor write and read.",
        )]
        compiled = torch.compile(lambda x, y, z: x + y * z, fullgraph=True)
        rows.append(timed(
            "fusion", "torch_compile", lambda: compiled(a, b, c),
            lambda result: bool(torch.allclose(result[:4096], eager()[:4096])),
            2 * size, 4 * size * element_bytes, repetitions, warmup,
            gpu, interval, "Compilation occurs during warmup; expected one fused kernel.",
        ))
        return rows

    def reduction_test():
        source = torch.linspace(0, 1, size, device=device)
        expected = source.double().sum().item()
        return [timed(
            "reduction", "sum", lambda: source.sum(),
            lambda result: math.isclose(result.item(), expected, rel_tol=2e-4),
            size - 1, size * element_bytes, repetitions, warmup,
            gpu, interval, "Many inputs produce one scalar; reduction synchronization matters.",
        )]

    def matmul_test():
        n = min(4096, max(128, int(math.sqrt(size))))
        a = torch.randn((n, n), device=device)
        b = torch.randn((n, n), device=device)
        reference = a @ b
        return [timed(
            "matmul", "fp32", lambda: a @ b,
            lambda result: bool(torch.allclose(result[:32, :32], reference[:32, :32])),
            2 * n**3, 3 * n**2 * element_bytes, repetitions, warmup,
            gpu, interval, "High-intensity compute reference; bytes are a reuse-aware minimum.",
        )]

    def launch_test():
        value = torch.ones(1, device=device)
        return [timed(
            "launch", "one_element_add", lambda: value.add_(1),
            lambda result: bool(torch.isfinite(result).all()),
            1, 2 * element_bytes, repetitions, warmup,
            gpu, interval, "Dominated by dispatch/launch overhead, not arithmetic.",
        )]

    return {
        "launch": launch_test, "copy": copy_test, "stride": stride_test,
        "fusion": fusion_test, "reduction": reduction_test, "matmul": matmul_test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="all")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--size", type=int, default=16_777_216)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.02)
    parser.add_argument("--out", default="gpu_learning_output/pytorch.json")
    args = parser.parse_args()

    names = ["launch", "copy", "stride", "fusion", "reduction", "matmul"]
    if args.list:
        print("\n".join(names))
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this lab does not fabricate GPU measurements.")
    torch.cuda.set_device(args.gpu)
    available = experiments(
        args.size, args.repetitions, args.warmup, args.gpu, args.interval
    )
    selected = names if args.experiment == "all" else [args.experiment]
    unknown = set(selected) - set(available)
    if unknown:
        raise SystemExit(f"Unknown experiments: {sorted(unknown)}")

    rows = [result for name in selected for result in available[name]()]
    report = {
        "gpu": torch.cuda.get_device_name(args.gpu),
        "pytorch": torch.__version__,
        "results": [asdict(row) for row in rows],
        "all_correct": all(row.correct for row in rows),
        "median_latency_us": statistics.median(row.latency_us for row in rows),
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    for row in rows:
        print(
            f"{row.experiment:10} {row.variant:20} {row.latency_us:10.2f} us "
            f"{row.bandwidth_gbps:9.2f} GB/s correct={row.correct}"
        )
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
