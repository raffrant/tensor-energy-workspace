"""Optimize tensor-contraction order, then benchmark the fixed path in PyTorch."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import opt_einsum as oe
import torch

from gpu_energy_bench.telemetry import TelemetrySampler


@dataclass(frozen=True)
class NetworkSpec:
    name: str
    expression: str
    boundary_labels: str
    physical_labels: str
    bond_labels: str


NETWORKS = {
    # Deliberately scrambled MPS operands: naïve left-to-right first forms
    # outer products, while a path optimizer reconnects neighboring bonds.
    "mps_scrambled": NetworkSpec(
        "mps_scrambled",
        "aix,wmv,ykz,vnb,xjy,zlw->ijklmn",
        "ab", "ijklmn", "xyzwv",
    ),
    # Generalization of the seed contraction in tensorcontraccuq.py.
    "seed_scrambled": NetworkSpec(
        "seed_scrambled",
        "yef,abx,fgh,xcdy->abcdegh",
        "", "abcdegh", "xyf",
    ),
    # A small tree with a central connector q.
    "tree_scrambled": NetworkSpec(
        "tree_scrambled",
        "aix,ckz,xyq,dlw,bjy,zwq->abcdijkl",
        "abcd", "ijkl", "xyzwq",
    ),
}


def _left_to_right_path(operand_count: int) -> list[tuple[int, int]]:
    return [(0, 1) for _ in range(operand_count - 1)]


def build_operands(spec: NetworkSpec, bond: int, physical: int,
                   dtype: torch.dtype, device: torch.device,
                   seed: int = 2026) -> list[torch.Tensor]:
    inputs = spec.expression.split("->")[0].split(",")
    dimensions = {label: bond for label in spec.bond_labels}
    dimensions.update({label: physical for label in spec.physical_labels})
    dimensions.update({label: 1 for label in spec.boundary_labels})
    generator = torch.Generator(device=device).manual_seed(seed)
    operands = []
    for labels in inputs:
        shape = tuple(dimensions[label] for label in labels)
        tensor = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        tensor = tensor / math.sqrt(max(1, math.prod(shape)))
        operands.append(tensor)
    return operands


def path_for(expression: str, operands: list[torch.Tensor],
             strategy: str) -> tuple[list[tuple[int, ...]], Any, float]:
    if strategy == "left":
        path = _left_to_right_path(len(operands))
        started = time.perf_counter()
        _, info = oe.contract_path(expression, *operands, optimize=path)
        planning_ms = (time.perf_counter() - started) * 1e3
        return path, info, planning_ms
    started = time.perf_counter()
    path, info = oe.contract_path(expression, *operands, optimize=strategy)
    planning_ms = (time.perf_counter() - started) * 1e3
    return path, info, planning_ms


def analyze_path_steps(expression: str, operands: list[torch.Tensor],
                       path: list[tuple[int, ...]]) -> list[dict[str, Any]]:
    """Describe leg elimination and GEMM-like dimensions at every path step."""
    input_expression, output_expression = expression.split("->")
    labels = [list(term) for term in input_expression.split(",")]
    dimensions = {
        label: extent
        for term, tensor in zip(labels, operands)
        for label, extent in zip(term, tensor.shape)
    }
    element_size = operands[0].element_size()
    steps = []
    for step_index, positions_tuple in enumerate(path):
        positions = sorted(positions_tuple)
        selected = [labels[position] for position in positions]
        others = [
            term for position, term in enumerate(labels) if position not in positions
        ]
        needed = set(output_expression)
        needed.update(label for term in others for label in term)
        ordered_union = list(dict.fromkeys(label for term in selected for label in term))
        result_labels = [label for label in ordered_union if label in needed]
        contracted = [label for label in ordered_union if label not in needed]
        output_elements = math.prod(dimensions[label] for label in result_labels)
        input_elements = [
            math.prod(dimensions[label] for label in term) for term in selected
        ]
        row: dict[str, Any] = {
            "step": step_index,
            "operand_positions": positions,
            "input_legs": [len(term) for term in selected],
            "contracted_labels": contracted,
            "contracted_leg_count": len(contracted),
            "contracted_dimension_product": math.prod(
                dimensions[label] for label in contracted
            ),
            "output_labels": "".join(result_labels),
            "output_leg_count": len(result_labels),
            "output_elements": output_elements,
            "input_elements": input_elements,
            "read_write_bytes_proxy": (
                sum(input_elements) + output_elements
            ) * element_size,
        }
        if len(selected) == 2:
            first, second = set(selected[0]), set(selected[1])
            batch_labels = (first & second) & set(result_labels)
            reduction_labels = (first & second) & set(contracted)
            left_free = (first - second) & set(result_labels)
            right_free = (second - first) & set(result_labels)
            batch = math.prod(dimensions[label] for label in batch_labels)
            m = math.prod(dimensions[label] for label in left_free)
            n = math.prod(dimensions[label] for label in right_free)
            k = math.prod(dimensions[label] for label in reduction_labels)
            flops = 2 * batch * m * n * k
            row.update({
                "gemm_batch": batch, "gemm_m": m, "gemm_n": n, "gemm_k": k,
                "pair_flops_estimate": flops,
                "arithmetic_intensity_flop_per_byte": (
                    flops / row["read_write_bytes_proxy"]
                    if row["read_write_bytes_proxy"] else 0.0
                ),
                "mnk_multiple_of_8": all(value % 8 == 0 for value in (m, n, k)),
            })
        steps.append(row)
        for position in reversed(positions):
            labels.pop(position)
        labels.append(result_labels)
    return steps


def _timed(device: torch.device, operation: Callable[[], torch.Tensor],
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
        samples = len(sampler.samples)
        energy = sampler.energy_joules() if samples >= 2 else None
        peak_memory = torch.cuda.max_memory_allocated(device)
    else:
        started = time.perf_counter()
        for _ in range(repetitions):
            output = operation()
        elapsed = time.perf_counter() - started
        samples, energy, peak_memory = 0, None, None
    return output, elapsed, energy, peak_memory, samples


def _state_diagnostics(output: torch.Tensor) -> dict[str, float]:
    state = output.reshape(-1)
    norm = torch.linalg.norm(state)
    probability = state.abs().double().square()
    probability = probability / probability.sum()
    nonzero = probability[probability > 0]
    shannon = float((-(nonzero * torch.log2(nonzero))).sum().item())
    bipartite = 0.0
    if output.ndim >= 2:
        cut = output.ndim // 2
        matrix = output.reshape(
            math.prod(output.shape[:cut]), math.prod(output.shape[cut:])
        )
        singular = torch.linalg.svdvals(matrix).double()
        weights = singular.square()
        weights = weights / weights.sum()
        weights = weights[weights > 0]
        bipartite = float((-(weights * torch.log2(weights))).sum().item())
    return {
        "final_state_norm": float(norm.item()),
        "amplitude_shannon_entropy_bits": shannon,
        "bipartite_entropy_bits": bipartite,
    }


def benchmark_network(
    spec: NetworkSpec, bonds: list[int], physical: int, strategies: list[str],
    dtype: torch.dtype, dtype_name: str, device: torch.device,
    repetitions: int, warmup: int, gpu: int, interval: float,
    reuse_count: int, max_intermediate_bytes: int = 512 * 1024**2,
) -> list[dict[str, Any]]:
    results = []
    for bond in bonds:
        operands = build_operands(spec, bond, physical, dtype, device)
        reference_path, _, _ = path_for(spec.expression, operands, "dp")
        reference = oe.contract(
            spec.expression, *operands, optimize=reference_path, backend="torch"
        )
        for strategy in strategies:
            path, info, planning_ms = path_for(spec.expression, operands, strategy)
            step_metrics = analyze_path_steps(spec.expression, operands, path)
            mean_contracted_legs = sum(
                step["contracted_leg_count"] for step in step_metrics
            ) / len(step_metrics)
            mean_intensity = sum(
                step.get("arithmetic_intensity_flop_per_byte", 0.0)
                for step in step_metrics
            ) / len(step_metrics)
            aligned_fraction = sum(
                bool(step.get("mnk_multiple_of_8")) for step in step_metrics
            ) / len(step_metrics)
            largest = int(info.largest_intermediate)
            intermediate_total = sum(int(value) for value in info.size_list)
            element_size = operands[0].element_size()
            if largest * element_size > max_intermediate_bytes:
                results.append({
                    "network": spec.name, "expression": spec.expression,
                    "bond_dimension": bond, "physical_dimension": physical,
                    "dtype": dtype_name, "strategy": strategy,
                    "path": [list(step) for step in path],
                    "step_metrics": step_metrics,
                    "mean_contracted_legs_per_step": mean_contracted_legs,
                    "max_contracted_dimension_product": max(
                        step["contracted_dimension_product"] for step in step_metrics
                    ),
                    "max_output_leg_count": max(
                        step["output_leg_count"] for step in step_metrics
                    ),
                    "mean_arithmetic_intensity": mean_intensity,
                    "gemm_aligned_step_fraction": aligned_fraction,
                    "planning_ms": planning_ms, "expression_build_ms": None,
                    "path_reuse_count": reuse_count,
                    "amortized_planning_ms": None, "execution_ms": None,
                    "amortized_end_to_end_ms": None,
                    "estimated_flops": int(info.opt_cost),
                    "naive_flops": int(info.naive_cost),
                    "theoretical_speedup_vs_naive": float(info.speedup),
                    "largest_intermediate_elements": largest,
                    "largest_intermediate_bytes": largest * element_size,
                    "total_intermediate_elements": intermediate_total,
                    "intermediate_write_bytes_proxy": intermediate_total * element_size,
                    "relative_error_vs_dp": None, "correct": False,
                    "energy_j": None, "joules_per_contraction": None,
                    "peak_allocator_memory_bytes": None, "telemetry_samples": 0,
                    "final_state_norm": None,
                    "amplitude_shannon_entropy_bits": None,
                    "bipartite_entropy_bits": None,
                    "skipped": True,
                    "skip_reason": "modeled intermediate exceeds safety limit",
                })
                continue
            build_started = time.perf_counter()
            expression = oe.contract_expression(
                spec.expression, *(tuple(tensor.shape) for tensor in operands),
                optimize=path,
            )
            expression_build_ms = (time.perf_counter() - build_started) * 1e3
            operation = lambda expression=expression: expression(
                *operands, backend="torch"
            )
            output, elapsed, energy, peak_memory, samples = _timed(
                device, operation, repetitions, warmup, gpu, interval
            )
            relative_error = float(
                (torch.linalg.norm(output - reference)
                 / torch.linalg.norm(reference)).item()
            )
            execution_ms = elapsed / repetitions * 1e3
            results.append({
                "network": spec.name,
                "expression": spec.expression,
                "bond_dimension": bond,
                "physical_dimension": physical,
                "dtype": dtype_name,
                "strategy": strategy,
                "path": [list(step) for step in path],
                "step_metrics": step_metrics,
                "mean_contracted_legs_per_step": mean_contracted_legs,
                "max_contracted_dimension_product": max(
                    step["contracted_dimension_product"] for step in step_metrics
                ),
                "max_output_leg_count": max(
                    step["output_leg_count"] for step in step_metrics
                ),
                "mean_arithmetic_intensity": mean_intensity,
                "gemm_aligned_step_fraction": aligned_fraction,
                "planning_ms": planning_ms,
                "expression_build_ms": expression_build_ms,
                "path_reuse_count": reuse_count,
                "amortized_planning_ms": (
                    planning_ms + expression_build_ms
                ) / max(1, reuse_count),
                "execution_ms": execution_ms,
                "amortized_end_to_end_ms": (
                    execution_ms
                    + (planning_ms + expression_build_ms) / max(1, reuse_count)
                ),
                "estimated_flops": int(info.opt_cost),
                "naive_flops": int(info.naive_cost),
                "theoretical_speedup_vs_naive": float(info.speedup),
                "largest_intermediate_elements": largest,
                "largest_intermediate_bytes": largest * element_size,
                "total_intermediate_elements": intermediate_total,
                "intermediate_write_bytes_proxy": intermediate_total * element_size,
                "relative_error_vs_dp": relative_error,
                "correct": relative_error < (1e-4 if dtype == torch.float32 else 1e-10),
                "energy_j": energy,
                "joules_per_contraction": (
                    energy / repetitions if energy is not None else None
                ),
                "peak_allocator_memory_bytes": peak_memory,
                "telemetry_samples": samples,
                "skipped": False,
                "skip_reason": None,
                **_state_diagnostics(output),
            })
    return results


def choose_paths(rows: list[dict[str, Any]], objective: str) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["network"], row["bond_dimension"]), []).append(row)
    choices = []
    for (network, bond), candidates in groups.items():
        feasible = [row for row in candidates if row["correct"]]
        metric = "joules_per_contraction" if objective == "energy" else "amortized_end_to_end_ms"
        if metric == "joules_per_contraction" and not any(
            row.get(metric) is not None for row in feasible
        ):
            metric = "amortized_end_to_end_ms"
        feasible = [row for row in feasible if row.get(metric) is not None]
        if not feasible:
            continue
        winner = min(feasible, key=lambda row: row[metric])
        choices.append({
            "network": network,
            "bond_dimension": bond,
            "strategy": winner["strategy"],
            "path": winner["path"],
            "selection_metric": metric,
            "selection_value": winner[metric],
            "planning_ms": winner["planning_ms"],
            "execution_ms": winner["execution_ms"],
            "largest_intermediate_bytes": winner["largest_intermediate_bytes"],
            "estimated_flops": winner["estimated_flops"],
        })
    return choices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--networks", nargs="+", choices=list(NETWORKS), default=list(NETWORKS))
    parser.add_argument("--bonds", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--physical", type=int, default=2)
    parser.add_argument("--strategies", nargs="+", choices=["left", "greedy", "dp", "optimal"],
                        default=["left", "greedy", "dp", "optimal"])
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--reuse-count", type=int, default=100)
    parser.add_argument("--max-intermediate-mb", type=int, default=512)
    parser.add_argument("--interval", type=float, default=0.02)
    parser.add_argument("--objective", choices=["energy", "latency"], default="energy")
    parser.add_argument("--out", default="gpu_learning_output/contraction_path_report.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu only for functional validation.")
    if device.type == "cuda":
        torch.cuda.set_device(args.gpu)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    rows = []
    for name in args.networks:
        rows.extend(benchmark_network(
            NETWORKS[name], args.bonds, args.physical, args.strategies,
            dtype, args.dtype, device, args.repetitions, args.warmup,
            args.gpu, args.interval, args.reuse_count,
            args.max_intermediate_mb * 1024**2,
        ))
    report = {
        "configuration": {key: value for key, value in vars(args).items()},
        "results": rows,
        "recommended_paths": choose_paths(rows, args.objective),
        "method": {
            "left": "fixed left-to-right baseline; may create outer products",
            "greedy": "locally cheapest next contraction",
            "dp": "dynamic-programming search over contraction subproblems",
            "optimal": "exhaustive optimal search; exponential planning cost",
            "latency_policy": "plan once, cache path, amortize planning over reuse_count",
        },
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    with target.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "report": str(target),
        "measurements": len(rows),
        "recommended_paths": report["recommended_paths"],
    }, indent=2))


if __name__ == "__main__":
    main()
