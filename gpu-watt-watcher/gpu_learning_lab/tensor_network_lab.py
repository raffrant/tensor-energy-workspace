"""QR/SVD and MPS-truncation sweeps for tensor-network GPU efficiency."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from gpu_energy_bench.telemetry import TelemetrySampler


@dataclass
class DecompositionResult:
    operation: str
    rows: int
    cols: int
    dtype: str
    spectrum: str
    tolerance: float | None
    retained_rank: int | None
    full_rank: int
    relative_error: float
    orthogonality_error: float | None
    entropy_bits: float | None
    elapsed_s: float
    latency_ms: float
    estimated_flops: float
    gflops_s: float
    input_bytes: int
    energy_j: float | None
    joules_per_decomposition: float | None
    peak_memory_bytes: int | None
    telemetry_samples: int


def _dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float64": torch.float64,
        "complex64": torch.complex64,
        "complex128": torch.complex128,
    }[name]


def _timer(device: torch.device, operation: Callable[[], Any],
           repetitions: int, warmup: int, gpu: int, interval: float):
    for _ in range(warmup):
        output = operation()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        sampler = TelemetrySampler(index=gpu, interval_s=interval)
        sampler.start()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(repetitions):
            output = operation()
        end.record()
        end.synchronize()
        sampler.stop()
        elapsed = begin.elapsed_time(end) / 1000.0
        energy = sampler.energy_joules() if len(sampler.samples) >= 2 else None
        peak = torch.cuda.max_memory_allocated(device)
        samples = len(sampler.samples)
    else:
        start = time.perf_counter()
        for _ in range(repetitions):
            output = operation()
        elapsed = time.perf_counter() - start
        energy, peak, samples = None, None, 0
    return output, elapsed, energy, peak, samples


def _spectrum_matrix(rows: int, cols: int, profile: str, dtype: torch.dtype,
                     device: torch.device, seed: int) -> torch.Tensor:
    rank = min(rows, cols)
    generator = torch.Generator(device=device).manual_seed(seed)
    left, _ = torch.linalg.qr(
        torch.randn((rows, rank), dtype=dtype, device=device, generator=generator),
        mode="reduced",
    )
    right, _ = torch.linalg.qr(
        torch.randn((cols, rank), dtype=dtype, device=device, generator=generator),
        mode="reduced",
    )
    index = torch.arange(rank, dtype=torch.float64, device=device)
    if profile == "exponential":
        singular = torch.exp(-index / max(1.0, rank / 16.0))
    elif profile == "power":
        singular = (index + 1.0).pow(-1.5)
    elif profile == "two_scale":
        singular = torch.where(index < rank // 8, 1.0, 0.02)
    elif profile == "flat":
        singular = torch.ones_like(index)
    else:
        raise ValueError(profile)
    singular = singular.to(dtype=left.real.dtype)
    return (left * singular.to(left.dtype)) @ right.mH


def _truncation(singular: torch.Tensor, tolerance: float,
                max_rank: int | None = None) -> tuple[int, float, float]:
    weights = singular.abs().double().square()
    total = weights.sum()
    target = total * (1.0 - tolerance**2)
    rank = int(torch.searchsorted(torch.cumsum(weights, 0), target).item()) + 1
    rank = min(rank, singular.numel(), max_rank or singular.numel())
    discarded = weights[rank:].sum()
    error = math.sqrt(float((discarded / total).item())) if total > 0 else 0.0
    probability = weights / total
    probability = probability[probability > 0]
    entropy = float((-(probability * torch.log2(probability))).sum().item())
    return rank, error, entropy


def decomposition_sweep(
    dimensions: list[int], aspects: list[float], tolerances: list[float],
    spectra: list[str], dtype_name: str, device: torch.device,
    repetitions: int, warmup: int, gpu: int, interval: float,
) -> list[DecompositionResult]:
    dtype = _dtype(dtype_name)
    element_size = torch.empty((), dtype=dtype).element_size()
    results: list[DecompositionResult] = []
    for dimension in dimensions:
        for aspect in aspects:
            rows = max(2, int(round(dimension * math.sqrt(aspect))))
            cols = max(2, int(round(dimension / math.sqrt(aspect))))
            for spectrum in spectra:
                matrix = _spectrum_matrix(rows, cols, spectrum, dtype, device, 1234)
                rank = min(rows, cols)

                (q, r), elapsed, energy, peak, samples = _timer(
                    device, lambda: torch.linalg.qr(matrix, mode="reduced"),
                    repetitions, warmup, gpu, interval,
                )
                identity = torch.eye(q.shape[1], dtype=dtype, device=device)
                orthogonality = float(
                    (torch.linalg.norm(q.mH @ q - identity) / math.sqrt(q.shape[1])).item()
                )
                qr_error = float(
                    (torch.linalg.norm(q @ r - matrix) / torch.linalg.norm(matrix)).item()
                )
                # Reduced QR estimate for m>=n; symmetric approximation otherwise.
                small, large = min(rows, cols), max(rows, cols)
                qr_flops = 2.0 * large * small**2 - (2.0 / 3.0) * small**3
                results.append(DecompositionResult(
                    "qr", rows, cols, dtype_name, spectrum, None, None, rank,
                    qr_error, orthogonality, None, elapsed, elapsed / repetitions * 1e3,
                    qr_flops * repetitions, qr_flops * repetitions / elapsed / 1e9,
                    rows * cols * element_size, energy,
                    energy / repetitions if energy is not None else None,
                    peak, samples,
                ))

                (u, singular, vh), elapsed, energy, peak, samples = _timer(
                    device, lambda: torch.linalg.svd(matrix, full_matrices=False),
                    repetitions, warmup, gpu, interval,
                )
                # Dense SVD estimate; used for relative comparisons, not a counter.
                svd_flops = 4.0 * large * small**2 + (8.0 / 3.0) * small**3
                for tolerance in tolerances:
                    retained, error, entropy = _truncation(singular, tolerance)
                    results.append(DecompositionResult(
                        "svd", rows, cols, dtype_name, spectrum, tolerance,
                        retained, rank, error, None, entropy, elapsed,
                        elapsed / repetitions * 1e3, svd_flops * repetitions,
                        svd_flops * repetitions / elapsed / 1e9,
                        rows * cols * element_size, energy,
                        energy / repetitions if energy is not None else None,
                        peak, samples,
                    ))
                    # Rank-aware randomized SVD can avoid computing the full
                    # spectrum. Oversampling improves stability near the cutoff.
                    q = min(rank, retained + min(8, max(2, retained // 4)))
                    (lu, ls, lv), low_elapsed, low_energy, low_peak, low_samples = _timer(
                        device,
                        lambda q=q: torch.svd_lowrank(matrix, q=q, niter=2),
                        repetitions, warmup, gpu, interval,
                    )
                    approximation = (
                        lu[:, :retained] * ls[:retained].to(lu.dtype)
                    ) @ lv[:, :retained].mH
                    low_error = float(
                        (torch.linalg.norm(matrix - approximation)
                         / torch.linalg.norm(matrix)).item()
                    )
                    low_flops = 4.0 * rows * cols * q
                    results.append(DecompositionResult(
                        "svd_lowrank", rows, cols, dtype_name, spectrum,
                        tolerance, retained, rank, low_error, None, entropy,
                        low_elapsed, low_elapsed / repetitions * 1e3,
                        low_flops * repetitions,
                        low_flops * repetitions / low_elapsed / 1e9,
                        rows * cols * element_size, low_energy,
                        low_energy / repetitions if low_energy is not None else None,
                        low_peak, low_samples,
                    ))
    return results


def _random_mps(length: int, physical: int, seed_bond: int, dtype: torch.dtype,
                device: torch.device, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(seed)
    bonds = [1]
    for cut in range(1, length):
        bonds.append(min(seed_bond, physical ** min(cut, length - cut)))
    bonds.append(1)
    return [
        torch.randn(
            (bonds[i], physical, bonds[i + 1]), dtype=dtype,
            device=device, generator=generator,
        ) / math.sqrt(bonds[i] * physical)
        for i in range(length)
    ]


def _random_gate(physical: int, dtype: torch.dtype, device: torch.device,
                 seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    raw = torch.randn(
        (physical**2, physical**2), dtype=dtype, device=device, generator=generator
    )
    q, _ = torch.linalg.qr(raw)
    return q.reshape(physical, physical, physical, physical)


def _tebd_run(length: int, physical: int, seed_bond: int, max_bond: int,
              steps: int, tolerance: float, dtype: torch.dtype,
              device: torch.device, seed: int) -> dict[str, float | int]:
    mps = _random_mps(length, physical, seed_bond, dtype, device, seed)
    gate = _random_gate(physical, dtype, device, seed + 1)
    discarded_total = 0.0
    ranks: list[int] = []
    entropies: list[float] = []
    for step in range(steps):
        parity = step % 2
        for site in range(parity, length - 1, 2):
            left, right = mps[site], mps[site + 1]
            theta = torch.einsum("lsm,mtr->lstr", left, right)
            theta = torch.einsum("uvst,lstr->luvr", gate, theta)
            dl, _, _, dr = theta.shape
            matrix = theta.reshape(dl * physical, physical * dr)
            u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
            rank, error, entropy = _truncation(singular, tolerance, max_bond)
            discarded_total += error**2
            ranks.append(rank)
            entropies.append(entropy)
            kept = singular[:rank]
            norm = torch.linalg.norm(kept)
            kept = kept / norm if norm > 0 else kept
            mps[site] = u[:, :rank].reshape(dl, physical, rank)
            mps[site + 1] = (kept[:, None] * vh[:rank]).reshape(
                rank, physical, dr
            )
    parameters = sum(tensor.numel() for tensor in mps)
    return {
        "max_bond": max_bond,
        "maximum_rank_used": max(ranks, default=1),
        "mean_rank": statistics.mean(ranks) if ranks else 1.0,
        "mean_entropy_bits": statistics.mean(entropies) if entropies else 0.0,
        "accumulated_discarded_weight": discarded_total,
        "mps_parameters": parameters,
    }


def mps_sweep(
    length: int, physical: int, seed_bond: int, max_bonds: list[int],
    steps: int, tolerance: float, dtype_name: str, device: torch.device,
    repetitions: int, warmup: int, gpu: int, interval: float,
) -> list[dict[str, Any]]:
    dtype = _dtype(dtype_name)
    rows = []
    for max_bond in max_bonds:
        operation = lambda b=max_bond: _tebd_run(
            length, physical, seed_bond, b, steps, tolerance, dtype, device, 2026
        )
        result, elapsed, energy, peak, samples = _timer(
            device, operation, repetitions, warmup, gpu, interval
        )
        rows.append({
            **result,
            "length": length, "physical_dimension": physical,
            "steps": steps, "tolerance": tolerance, "dtype": dtype_name,
            "elapsed_s": elapsed,
            "latency_s_per_run": elapsed / repetitions,
            "energy_j": energy,
            "joules_per_run": energy / repetitions if energy is not None else None,
            "peak_memory_bytes": peak,
            "telemetry_samples": samples,
        })
    return rows


def choose_sweet_spot(rows: list[dict[str, Any]], max_error: float,
                      objective: str) -> dict[str, Any] | None:
    feasible = [
        row for row in rows
        if row.get("accumulated_discarded_weight", row.get("relative_error", math.inf))
        <= max_error
    ]
    if not feasible:
        return None
    key = "joules_per_run" if objective == "energy" else "latency_s_per_run"
    if objective == "energy" and not any(row.get(key) is not None for row in feasible):
        key = "latency_s_per_run"
    candidates = [row for row in feasible if row.get(key) is not None]
    return min(candidates, key=lambda row: row[key]) if candidates else None


def decomposition_recommendations(
    rows: list[dict[str, Any]], objective: str
) -> dict[str, Any]:
    choices = []
    groups: dict[tuple[int, int, str, float], list[dict[str, Any]]] = {}
    for row in rows:
        if row["operation"] not in {"svd", "svd_lowrank"}:
            continue
        groups.setdefault(
            (row["rows"], row["cols"], row["spectrum"], row["tolerance"]), []
        ).append(row)
    for key, candidates in groups.items():
        tolerance = key[3]
        feasible = [
            row for row in candidates
            if row["relative_error"] <= tolerance * 1.25
        ]
        metric = "joules_per_decomposition" if objective == "energy" else "latency_ms"
        if metric == "joules_per_decomposition" and not any(
            row.get(metric) is not None for row in feasible
        ):
            metric = "latency_ms"
        feasible = [row for row in feasible if row.get(metric) is not None]
        if feasible:
            winner = min(feasible, key=lambda row: row[metric])
            choices.append({
                "rows": key[0], "cols": key[1], "spectrum": key[2],
                "tolerance": tolerance, "chosen_algorithm": winner["operation"],
                "retained_rank": winner["retained_rank"],
                "relative_error": winner["relative_error"],
                "selection_metric": metric,
                "selection_value": winner[metric],
            })
    throughput = {}
    for operation in ("qr", "svd", "svd_lowrank"):
        candidates = [row for row in rows if row["operation"] == operation]
        if candidates:
            best = max(candidates, key=lambda row: row["gflops_s"])
            throughput[operation] = {
                "rows": best["rows"], "cols": best["cols"],
                "spectrum": best["spectrum"], "gflops_s": best["gflops_s"],
                "note": "Throughput sweet spot; dimensions are not equivalent workloads.",
            }
    return {
        "rank_aware_choices": choices,
        "best_measured_throughput_by_operation": throughput,
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    for label in ("decomposition_results", "mps_results"):
        rows = report.get(label) or []
        if rows:
            csv_path = path.with_name(f"{path.stem}_{label}.csv")
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["decomposition", "mps", "all"], default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--dimensions", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--aspects", nargs="+", type=float, default=[0.25, 1.0, 4.0])
    parser.add_argument("--spectra", nargs="+", default=["exponential", "power", "flat"])
    parser.add_argument("--tolerances", nargs="+", type=float, default=[1e-2, 1e-3, 1e-4])
    parser.add_argument("--length", type=int, default=12)
    parser.add_argument("--physical", type=int, default=2)
    parser.add_argument("--seed-bond", type=int, default=8)
    parser.add_argument("--max-bonds", nargs="+", type=int, default=[8, 16, 32, 64, 128])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--mps-tolerance", type=float, default=1e-6)
    parser.add_argument("--max-accumulated-error", type=float, default=1e-3)
    parser.add_argument("--objective", choices=["energy", "latency"], default="energy")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--interval", type=float, default=0.02)
    parser.add_argument("--out", default="gpu_learning_output/tensor_network_report.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu only for functional validation.")
    if device.type == "cuda":
        torch.cuda.set_device(args.gpu)

    report: dict[str, Any] = {"configuration": vars(args)}
    if args.mode in {"decomposition", "all"}:
        decomposition = decomposition_sweep(
            args.dimensions, args.aspects, args.tolerances, args.spectra,
            args.dtype, device, args.repetitions, args.warmup, args.gpu, args.interval,
        )
        report["decomposition_results"] = [asdict(row) for row in decomposition]
        report["decomposition_recommendations"] = decomposition_recommendations(
            report["decomposition_results"], args.objective
        )
    if args.mode in {"mps", "all"}:
        mps = mps_sweep(
            args.length, args.physical, args.seed_bond, args.max_bonds,
            args.steps, args.mps_tolerance, args.dtype, device,
            args.repetitions, args.warmup, args.gpu, args.interval,
        )
        report["mps_results"] = mps
        report["sweet_spot"] = choose_sweet_spot(
            mps, args.max_accumulated_error, args.objective
        )
    _write_report(Path(args.out), report)
    print(json.dumps({
        "report": args.out,
        "decompositions": len(report.get("decomposition_results", [])),
        "mps_configurations": len(report.get("mps_results", [])),
        "sweet_spot": report.get("sweet_spot"),
    }, indent=2))


if __name__ == "__main__":
    main()
