"""Energy calibration producer for the sibling TensorContract repository."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .measurement import measure_execution
from . import nvml_utils as nv


RAW_SCHEMA = "gpu-watt-watcher.tensorcontract_raw_energy"
RAW_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RawPlanMeasurement:
    split: str
    workload: str
    plan_name: str
    plan_order: tuple[tuple[str, str], ...]
    backend: str
    dtype: str
    total_flops: int
    bytes_moved: int
    peak_intermediate_elements: int
    step_count: int
    iterations: int
    runtime_seconds: float
    energy_joules: float | None
    energy_per_contraction_joules: float | None
    measurement_method: str
    measurement_valid: bool
    power_sample_count: int
    fallback_reason: str | None
    correctness_absolute_error: float | None
    correctness_valid: bool
    synthetic: bool
    planning_seconds: float = 0.0
    preparation_seconds: float = 0.0
    compilation_seconds: float = 0.0
    warmup_seconds: float = 0.0
    measured_execution_seconds: float = 0.0
    validation_seconds: float = 0.0
    relative_frobenius_error: float | None = None
    planner_selected: bool = False
    default_selected: bool = False


def reference64(network, plan, execute):
    copy = network.copy()
    copy.nodes = {k: v.with_data(v.data.astype(np.float64)) for k, v in network.nodes.items()}
    return execute(copy, plan)


def check_output(actual, reference, dtype):
    actual = np.asarray(actual, dtype=np.float64)
    if actual.shape != reference.shape or not (np.isfinite(actual).all() and np.isfinite(reference).all()):
        return None, None, False
    atol, rtol = {"float16": (0.02, 0.005), "float32": (2e-5, 2e-6)}[dtype]
    delta = actual - reference
    norm = float(np.linalg.norm(reference.ravel()))
    error = float(np.linalg.norm(delta.ravel()))
    relative = error / norm if norm else (None if error else 0.0)
    ok = error <= atol * np.sqrt(actual.size) + rtol * norm
    return float(np.max(np.abs(delta), initial=0)), relative, bool(ok)


def expanded_holdout():
    _, _, _, Index, TensorNetwork, TensorNode, _, _ = _load_tensorcontract()
    for i in range(27):
        rng = np.random.default_rng(500 + i)
        network = TensorNetwork(open_indices=("x", "y", "z"))
        for label, size in zip("abcxyz", (6+i, 12, 8, 10, 7, 9)):
            network.add_index(Index(label, size))
        for labels in ("abc", "ax", "by", "cz"):
            shape = tuple(network.indices[k].dimension for k in labels)
            network.add_node(TensorNode(labels, tuple(labels), data=rng.normal(size=shape).astype(np.float32)))
        yield f"heldout-star-{i}", network


def _load_tensorcontract():
    workspace = Path(__file__).resolve().parents[2]
    source = workspace / "tensorcontract" / "src"
    if not source.is_dir():
        raise RuntimeError(f"tensorcontract sibling source not found: {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from tensorcontract.backend import execute_numpy, execute_torch
    from tensorcontract.energy_calibration import EnergyProfile
    from tensorcontract.ir import Index, TensorNetwork, TensorNode
    from tensorcontract.planner import PlanConstraints, plan_contraction
    return execute_numpy, execute_torch, EnergyProfile, Index, TensorNetwork, TensorNode, PlanConstraints, plan_contraction


def _network(name: str, dimensions: tuple[int, ...], seed: int):
    _, _, _, Index, TensorNetwork, TensorNode, _, _ = _load_tensorcontract()
    rng = np.random.default_rng(seed)
    labels = tuple(chr(ord("a") + position) for position in range(len(dimensions)))
    network = TensorNetwork(open_indices=(labels[0], labels[-1]))
    for index, size in zip(labels, dimensions):
        network.add_index(Index(index, size))
    for position, (left, right) in enumerate(zip(labels, labels[1:])):
        shape = (network.indices[left].dimension, network.indices[right].dimension)
        network.add_node(TensorNode(
            f"tensor{position}", (left, right),
            data=rng.normal(size=shape).astype(np.float32),
        ))
    return name, network


def representative_workloads():
    return (
        _network("train-three-factor", (48, 64, 40, 56), 1),
        _network("train-four-factor", (10, 30, 20, 40, 15), 2),
        _network("train-five-factor", (12, 36, 16, 28, 20, 32), 3),
    )


def held_out_workloads():
    return (
        _network("heldout-four-factor", (16, 96, 12, 80, 20), 101),
        _network("heldout-five-factor", (20, 44, 18, 52, 14, 36), 102),
    )


def _single_method(rows):
    methods = {row.measurement_method for row in rows}
    if len(methods) != 1:
        raise ValueError("use one measurement method across calibration and validation")
    return methods.pop()


def fit_nonnegative_coefficients(rows: list[RawPlanMeasurement]) -> tuple[np.ndarray, dict[str, float]]:
    valid = [row for row in rows if row.measurement_valid and row.correctness_valid and row.energy_per_contraction_joules is not None and 0 < row.energy_per_contraction_joules < np.inf]
    if len(valid) < 3:
        raise ValueError("at least three valid calibration measurements are required")
    _single_method(valid)
    matrix = np.asarray([[row.total_flops, row.bytes_moved, row.step_count] for row in valid], dtype=float)
    target = np.asarray([row.energy_per_contraction_joules for row in valid], dtype=float)
    best = None
    for count in range(1, 4):
        for active in itertools.combinations(range(3), count):
            fitted = np.zeros(3)
            fitted[list(active)] = np.maximum(0.0, np.linalg.lstsq(matrix[:, active], target, rcond=None)[0])
            residual = float(np.sum((matrix @ fitted - target) ** 2))
            if best is None or residual < best[0]:
                best = residual, fitted
    assert best is not None
    coefficients = best[1]
    predicted = matrix @ coefficients
    absolute = np.abs(predicted - target)
    return coefficients, {
        "training_samples": len(valid),
        "training_mae_joules": float(np.mean(absolute)),
        "training_max_absolute_error_joules": float(np.max(absolute)),
    }


def validate_held_out(rows: list[RawPlanMeasurement], coefficients: np.ndarray) -> dict[str, Any]:
    valid = [row for row in rows if row.measurement_valid and row.correctness_valid and row.energy_per_contraction_joules is not None and 0 < row.energy_per_contraction_joules < np.inf]
    details = []
    agreements = []
    rankings = []
    for workload in sorted({row.workload for row in valid}):
        group = [row for row in valid if row.workload == workload]
        for row in group:
            prediction = float(np.dot(coefficients, (row.total_flops, row.bytes_moved, row.step_count)))
            absolute = abs(prediction - row.energy_per_contraction_joules)
            details.append({
                "workload": workload, "plan_name": row.plan_name,
                "predicted_energy_joules": prediction,
                "model_terms_joules": {
                    "flops": float(coefficients[0] * row.total_flops),
                    "estimated_bytes": float(coefficients[1] * row.bytes_moved),
                    "steps": float(coefficients[2] * row.step_count),
                },
                "measured_energy_joules": row.energy_per_contraction_joules,
                "absolute_error_joules": absolute,
                "relative_error": absolute / row.energy_per_contraction_joules,
            })
        measured_best = min(group, key=lambda row: (row.energy_per_contraction_joules, row.plan_name))
        default = next((row for row in group if row.default_selected), None)
        deployed = next((row for row in group if row.planner_selected), None)
        predicted_best = deployed or min(group, key=lambda row: (
            float(np.dot(coefficients, (row.total_flops, row.bytes_moved, row.step_count))), row.plan_name,
        ))
        # Heuristic candidates can have different names but the same actual
        # contraction order; ranking agreement is about executable plans.
        agrees = measured_best.plan_order == predicted_best.plan_order
        agreements.append(agrees)
        rankings.append({
            "workload": workload,
            "measured_lowest_energy_plan": measured_best.plan_name,
            "measured_lowest_energy_plan_order": measured_best.plan_order,
            "predicted_lowest_energy_plan": predicted_best.plan_name,
            "predicted_lowest_energy_plan_order": predicted_best.plan_order,
            "agreement": agrees,
            "distinct_orders": len({r.plan_order for r in group}),
            "default_plan": default.plan_name if default else None,
            "saved_vs_default_joules": (default.energy_per_contraction_joules -
                                        predicted_best.energy_per_contraction_joules) if default else None,
            "energy_regret": predicted_best.energy_per_contraction_joules / measured_best.energy_per_contraction_joules - 1,
        })
    return {
        "held_out_samples": len(details),
        "mean_absolute_error_joules": float(np.mean([item["absolute_error_joules"] for item in details])) if details else None,
        "mean_relative_error": float(np.mean([item["relative_error"] for item in details])) if details else None,
        "plan_ranking_agreement_fraction": float(np.mean(agreements)) if agreements else None,
        "all_plan_rankings_agree": bool(agreements and all(agreements)),
        "mean_energy_regret": float(np.mean([r["energy_regret"] for r in rankings])) if rankings else None,
        "rankings": rankings,
        "details": details,
    }


def _order(plan):
    return tuple((step.left, step.right) for step in plan.steps)


def _shortlist(network, dtype, coefficients):
    """Time the deployed choice, ordinary default and a distinct challenger."""
    _, _, Profile, _, _, _, Constraints, plan = _load_tensorcontract()
    precision = np.dtype(dtype).itemsize
    default = plan(network, Constraints(precision_bytes=precision))
    # Training uses a FLOP-only search prior. Held-out data never enters the fit.
    weights = (1., 0., 0.) if coefficients is None else coefficients
    prior = Profile("search", None, "torch", dtype, "search", *map(float, weights),
                    "2000-01-01T00:00:00+00:00", "candidate generation")
    search = plan(network, Constraints(precision_bytes=precision, energy_objective=True,
                                       energy_profile=prior))
    ordered = sorted(search.candidates, key=lambda p: (p.estimated_energy_joules, p.total_flops))
    unique = {}
    for candidate in (default.selected, search.selected, *default.candidates, *ordered):
        if len(unique) >= 2 and candidate.total_flops > 10 * default.selected.total_flops:
            continue
        unique.setdefault(_order(candidate), candidate)
    return search, list(unique.values())[:3], _order(default.selected)


def _synthetic_measurements(split: str, workloads, backend: str, dtype: str, coefficients=None) -> list[RawPlanMeasurement]:
    execute_numpy, _, _, _, _, _, PlanConstraints, plan_contraction = _load_tensorcontract()
    truth = np.asarray((2.0e-10, 7.5e-11, 2.0e-4))
    rows = []
    for workload_index, (name, network) in enumerate(workloads):
        planning, plans, default = _shortlist(network, dtype, coefficients)
        reference = reference64(network, plans[0], execute_numpy)
        for plan_index, plan in enumerate(plans):
            actual = execute_numpy(network, plan)
            error, relative, correct = check_output(actual, reference, dtype)
            energy = float(np.dot(truth, (plan.total_flops, plan.estimated_bytes_moved, len(plan.steps))))
            # Fixed small held-out perturbation prevents a perfect-fit claim.
            if split == "held-out":
                energy *= 1.0 + 0.01 * (workload_index + plan_index + 1)
            rows.append(RawPlanMeasurement(
                split, name, plan.name, tuple((step.left, step.right) for step in plan.steps),
                backend, dtype, plan.total_flops, plan.estimated_bytes_moved,
                plan.peak_elements, len(plan.steps), 1, energy / 70.0, energy, energy,
                "synthetic-fixture", True, 0, None, error, correct, True,
                planning.planning_seconds, 0.0, 0.0, 0.0, energy / 70.0, 0.0, relative,
                _order(plan) == _order(planning.selected), _order(plan) == default,
            ))
    return rows


def _real_measurements(split: str, workloads, backend: str, dtype: str, gpu_index: int, iterations: int, warmup: int, interval: float, min_duration: float, coefficients=None, trial=None) -> list[RawPlanMeasurement]:
    execute_numpy, execute_torch, _, _, _, _, PlanConstraints, plan_contraction = _load_tensorcontract()
    import torch
    from .device_match import physical_index
    board = physical_index(torch.cuda.get_device_properties(gpu_index).uuid)
    torch_dtype = getattr(torch, dtype)
    rows = []
    for name, network in workloads:
        planning, plans, default = _shortlist(network, dtype, coefficients)
        reference = reference64(network, plans[0], execute_numpy)
        preparation_started = time.perf_counter()
        bindings = {
            node_name: torch.as_tensor(node.data, device=f"cuda:{gpu_index}", dtype=torch_dtype)
            for node_name, node in network.nodes.items()
        }
        torch.cuda.synchronize(gpu_index)
        preparation_seconds = time.perf_counter() - preparation_started
        if trial is not None:
            plans.append(replace(plans[0], name="repeat-default"))
            if trial % 2:
                plans.reverse()
        for plan in plans:
            operation = lambda plan=plan: execute_torch(network, plan, bindings)
            compilation_started = time.perf_counter()
            operation()  # compilation/lazy initialization
            torch.cuda.synchronize(gpu_index)
            compilation_seconds = time.perf_counter() - compilation_started
            warmup_started = time.perf_counter()
            for _ in range(warmup):
                operation()
            torch.cuda.synchronize(gpu_index)
            # Match the timed operation before sampling a rolling NVML power average.
            while time.perf_counter() - warmup_started < 1.25:
                for _ in range(8):
                    operation()
                torch.cuda.synchronize(gpu_index)
            warmup_seconds = time.perf_counter() - warmup_started
            measured_iterations = iterations
            if measured_iterations == 0:
                measured_iterations = 128

            def execute_repeatedly():
                result = None
                nonlocal measured_iterations
                started = time.perf_counter()
                done = 0
                while True:
                    for _ in range(min(128, measured_iterations - done)):
                        result = operation()
                        done += 1
                    if not iterations:
                        torch.cuda.synchronize(gpu_index)
                        if time.perf_counter() - started >= min_duration:
                            measured_iterations = done
                            break
                        measured_iterations = done + 128
                    elif done == iterations:
                        break
                return result

            measured = measure_execution(
                execute_repeatedly,
                lambda: torch.cuda.synchronize(gpu_index), gpu_index=board,
                sample_interval_s=interval, isolate_counter=True,
            )
            validation_started = time.perf_counter()
            actual = measured.value.float().cpu().numpy()
            error, relative, correct = check_output(actual, reference, dtype)
            validation_seconds = time.perf_counter() - validation_started
            if measured.measurement.duration_s < 1.0:
                raise RuntimeError("energy window shorter than one second; increase iterations or use auto timing")
            valid = bool(measured.measurement.valid and correct)
            energy = measured.measurement.energy_j if valid else None
            rows.append(RawPlanMeasurement(
                split, name, plan.name, tuple((step.left, step.right) for step in plan.steps),
                backend, dtype, plan.total_flops, plan.estimated_bytes_moved,
                plan.peak_elements, len(plan.steps), measured_iterations,
                measured.measurement.duration_s / measured_iterations,
                energy, None if energy is None else energy / measured_iterations,
                measured.measurement.method, measured.measurement.valid, measured.measurement.sample_count,
                measured.measurement.fallback_reason, error, correct, False,
                planning.planning_seconds, preparation_seconds,
                compilation_seconds, warmup_seconds,
                measured.measurement.duration_s, validation_seconds, relative,
                _order(plan) == _order(planning.selected), _order(plan) == default,
            ))
    return rows


def calibrate(*, output: Path, raw_output: Path, backend: str = "torch", dtype: str = "float32", gpu_index: int = 0, iterations: int = 0, warmup: int = 3, interval: float = 0.05, min_duration: float = 3.0, synthetic: bool = False, expanded: bool = False):
    validation = held_out_workloads() + (tuple(expanded_holdout()) if expanded else ())
    _, _, EnergyProfile, _, _, _, _, _ = _load_tensorcontract()
    generated_at = datetime.now(timezone.utc).isoformat()
    if synthetic:
        training = _synthetic_measurements("calibration", representative_workloads(), backend, dtype)
        coefficients, training_quality = fit_nonnegative_coefficients(training)
        held_out = _synthetic_measurements("held-out", validation, backend, dtype, coefficients)
        device_name, device_uuid, method = "SYNTHETIC TEST DEVICE", None, "synthetic-fixture"
    else:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("compatible NVIDIA CUDA hardware is unavailable; use --synthetic only for workflow testing")
        training = _real_measurements("calibration", representative_workloads(), backend, dtype, gpu_index, iterations, warmup, interval, min_duration)
        coefficients, training_quality = fit_nonnegative_coefficients(training)
        held_out = _real_measurements("held-out", validation, backend, dtype, gpu_index, iterations, warmup, interval, min_duration, coefficients)
        from .device_match import physical_index
        identity = nv.identify(physical_index(torch.cuda.get_device_properties(gpu_index).uuid))
        device_name, device_uuid = identity["name"], identity["uuid"]
        invalid = [
            f"{row.split}/{row.workload}/{row.plan_name}"
            for row in training + held_out
            if not row.measurement_valid or not row.correctness_valid
        ]
        if invalid:
            raise RuntimeError(
                "calibration requires every candidate plan to have valid energy and "
                f"correct output; invalid: {', '.join(invalid)}"
            )
        method = _single_method(training + held_out)
    held_out_quality = validate_held_out(held_out, coefficients)
    profile = EnergyProfile(
        device_name=device_name, device_uuid=device_uuid, backend=backend, dtype=dtype,
        measurement_method=method, joules_per_flop=float(coefficients[0]),
        joules_per_byte_moved=float(coefficients[1]), joules_per_launch=float(coefficients[2]),
        calibration_timestamp=generated_at,
        workload="three to five factor tensor contraction calibration",
        provenance={"producer": "gpu-watt-watcher", "synthetic": synthetic},
        quality={
            **training_quality,
            **{
                key: value for key, value in held_out_quality.items()
                if key not in ("details", "rankings")
            },
        },
    )
    raw = {
        "schema_name": RAW_SCHEMA, "schema_version": RAW_SCHEMA_VERSION,
        "generated_at": generated_at, "synthetic": synthetic,
        "profile_id": profile.profile_id,
        "measurements": [asdict(row) for row in training + held_out],
        "held_out_validation": held_out_quality,
    }
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    raw_output.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    profile.write_json(output)
    return profile, raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("profiles/tensorcontract-energy-v1.json"))
    parser.add_argument("--raw-output", type=Path, default=Path("profiles/tensorcontract-energy-raw-v1.json"))
    parser.add_argument("--backend", default="torch", choices=("torch",))
    parser.add_argument("--dtype", default="float32", choices=("float16", "float32"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=0,
                        help="fixed repetitions per plan; 0 targets --min-duration")
    parser.add_argument("--min-duration", type=float, default=3.0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.iterations < 0 or args.warmup < 0 or args.interval <= 0 or args.min_duration <= 0:
        parser.error("iterations/warmup must be nonnegative; interval/min-duration must be positive")
    profile, raw = calibrate(
        output=args.output, raw_output=args.raw_output, backend=args.backend,
        dtype=args.dtype, gpu_index=args.gpu, iterations=args.iterations,
        warmup=args.warmup, interval=args.interval,
        min_duration=args.min_duration, synthetic=args.synthetic, expanded=args.expanded,
    )
    print(f"profile: {args.output} ({profile.profile_id})")
    print(f"raw measurements: {args.raw_output}")
    print(f"synthetic: {raw['synthetic']}")
    print(f"held-out ranking agreement: {raw['held_out_validation']['plan_ranking_agreement_fraction']}")


if __name__ == "__main__":
    main()
