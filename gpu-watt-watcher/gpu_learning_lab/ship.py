"""Build, benchmark, profile, and regression-gate the GPU learning lab."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gpu_energy_bench.hardware import inventory
from gpu_energy_bench.telemetry import TelemetrySampler
from .ncu_parser import parse_ncu_csv, summarize_counters

ROOT = Path(__file__).resolve().parent
CUDA_DIR = ROOT / "cuda"
SUITES = {
    "basic": (CUDA_DIR / "gpu_lab", [
        "launch", "copy", "vector", "stride", "fusion", "reduction", "matmul",
    ]),
    "advanced": (CUDA_DIR / "advanced_lab", [
        "launch", "divergence", "cache", "precision", "transfer",
    ]),
}


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def doctor(args: argparse.Namespace) -> int:
    import torch

    checks = {
        "python": sys.version.split()[0],
        "nvcc": shutil.which("nvcc"),
        "ncu": shutil.which("ncu"),
        "compute_sanitizer": shutil.which("compute-sanitizer"),
        "nvidia_smi": shutil.which("nvidia-smi"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if args.build:
        proc = subprocess.run(["make"], cwd=CUDA_DIR)
        checks["build_returncode"] = proc.returncode
    print(json.dumps(checks, indent=2))
    return 0 if checks.get("build_returncode", 0) == 0 else 1


def _parse_json_lines(stdout: str) -> list[dict[str, Any]]:
    rows = []
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "experiment" in value:
            rows.append(value)
    return rows


def _run_trial(binary: Path, experiment: str, args: argparse.Namespace) -> list[dict]:
    command = [
        str(binary), "--experiment", experiment,
        "--elements", str(args.elements),
        "--repetitions", str(args.repetitions),
        "--warmup", str(args.warmup),
        "--block", str(args.block),
    ]
    if binary.name == "gpu_lab":
        command += ["--matrix-size", str(args.matrix_size)]
    else:
        command += ["--trace-loops", str(args.trace_loops)]
    sampler = TelemetrySampler(index=args.gpu, interval_s=args.interval)
    sampler.start()
    proc = subprocess.run(command, capture_output=True, text=True)
    sampler.stop()
    if proc.returncode:
        raise RuntimeError(
            f"{binary.name}/{experiment} failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    rows = _parse_json_lines(proc.stdout)
    avg_power = sampler.avg_power_w() if len(sampler.samples) >= 2 else None
    for row in rows:
        row.update({
            "process_avg_power_w": avg_power,
            "estimated_kernel_energy_j": (
                avg_power * row["elapsed_s"] if avg_power is not None else None
            ),
            "energy_estimate_note": (
                "Kernel time multiplied by average power over the enclosing native experiment; "
                "use an external meter or instrumented native range for audit-grade energy."
            ),
            "telemetry_samples": len(sampler.samples),
            "stderr": proc.stderr.strip(),
        })
    return rows


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["experiment"], row["variant"]), []).append(row)
    output = []
    for (experiment, variant), trials in sorted(groups.items()):
        latency = [float(row["latency_us"]) for row in trials]
        energy = [
            float(row["estimated_kernel_energy_j"]) for row in trials
            if row.get("estimated_kernel_energy_j") is not None
        ]
        throughput = [float(row.get("throughput_per_s", row.get("gops_s", 0))) for row in trials]
        output.append({
            "experiment": experiment,
            "variant": variant,
            "trials": len(trials),
            "all_correct": all(bool(row.get("correct")) for row in trials),
            "latency_us_median": statistics.median(latency),
            "latency_us_p95": _percentile(latency, 0.95),
            "latency_us_stdev": statistics.stdev(latency) if len(latency) > 1 else 0.0,
            "throughput_median": statistics.median(throughput),
            "estimated_energy_j_median": statistics.median(energy) if energy else None,
        })
    return output


def run(args: argparse.Namespace) -> int:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Run `python -m gpu_learning_lab.ship doctor --build` "
            "to verify the toolchain, then execute benchmarks on a host with GPU access."
        )
    if args.build:
        subprocess.run(["make"], cwd=CUDA_DIR, check=True)
    suites = list(SUITES) if args.suite == "both" else [args.suite]
    all_rows = []
    for suite in suites:
        binary, experiments = SUITES[suite]
        if not binary.exists():
            raise SystemExit(f"Missing {binary}; run with --build.")
        for experiment in experiments:
            if args.experiments and experiment not in args.experiments:
                continue
            for trial in range(args.trials):
                print(f"[{suite}] {experiment} trial {trial + 1}/{args.trials}", file=sys.stderr)
                rows = _run_trial(binary, experiment, args)
                for row in rows:
                    row.update({"suite": suite, "trial": trial + 1})
                all_rows.extend(rows)
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": inventory(args.gpu),
        "configuration": {
            key: value for key, value in vars(args).items() if key != "func"
        },
        "summary": _aggregate(all_rows),
        "raw_results": all_rows,
        "measurement_policy": {
            "primary_objective": "joules per correct result under a latency constraint",
            "timing": "CUDA events around repeated steady-state device work",
            "energy": "estimated per row from enclosing-process NVML average power",
            "correctness": "native golden checks must all pass",
        },
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"Report: {target}")
    return 0 if all(row["all_correct"] for row in report["summary"]) else 2


DEFAULT_NCU_METRICS = ",".join([
    "dram__bytes_read.sum", "dram__bytes_write.sum",
    "lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__thread_inst_executed_per_inst_executed.ratio",
    "launch__registers_per_thread",
])


def profile(args: argparse.Namespace) -> int:
    binary, _ = SUITES[args.suite]
    command = [
        "ncu", "--csv", "--page", "raw", "--metrics", args.metrics,
        str(binary), "--experiment", args.experiment,
        "--elements", str(args.elements), "--repetitions", "1", "--warmup", "1",
    ]
    proc = subprocess.run(command, capture_output=True, text=True)
    combined = proc.stdout + "\n" + proc.stderr
    rows = parse_ncu_csv(combined)
    report = {
        "command": command,
        "returncode": proc.returncode,
        "summary": summarize_counters(rows),
        "rows": rows,
        "raw_output": combined,
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Profile: {target}")
    if proc.returncode:
        print(combined, file=sys.stderr)
    return proc.returncode


def gate(args: argparse.Namespace) -> int:
    baseline = json.loads(Path(args.baseline).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    base = {
        (row["experiment"], row["variant"]): row for row in baseline["summary"]
    }
    failures = []
    comparisons = []
    for current in candidate["summary"]:
        key = (current["experiment"], current["variant"])
        previous = base.get(key)
        if not previous:
            continue
        latency_change = (
            current["latency_us_median"] / previous["latency_us_median"] - 1.0
        )
        energy_change = None
        if (
            current.get("estimated_energy_j_median") is not None
            and previous.get("estimated_energy_j_median") not in {None, 0}
        ):
            energy_change = (
                current["estimated_energy_j_median"]
                / previous["estimated_energy_j_median"] - 1.0
            )
        passed = (
            current["all_correct"]
            and latency_change <= args.max_latency_regression
            and (energy_change is None or energy_change <= args.max_energy_regression)
        )
        item = {
            "experiment": key[0], "variant": key[1], "passed": passed,
            "latency_change_fraction": latency_change,
            "energy_change_fraction": energy_change,
        }
        comparisons.append(item)
        if not passed:
            failures.append(item)
    output = {"passed": not failures, "comparisons": comparisons, "failures": failures}
    print(json.dumps(output, indent=2))
    return 0 if not failures else 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("doctor")
    check.add_argument("--build", action="store_true")
    check.set_defaults(func=doctor)

    benchmark = sub.add_parser("run")
    benchmark.add_argument("--suite", choices=["basic", "advanced", "both"], default="both")
    benchmark.add_argument("--experiments", nargs="*")
    benchmark.add_argument("--trials", type=int, default=5)
    benchmark.add_argument("--elements", type=int, default=16_777_216)
    benchmark.add_argument("--repetitions", type=int, default=100)
    benchmark.add_argument("--warmup", type=int, default=10)
    benchmark.add_argument("--block", type=int, default=256)
    benchmark.add_argument("--matrix-size", type=int, default=1024)
    benchmark.add_argument("--trace-loops", type=int, default=16)
    benchmark.add_argument("--gpu", type=int, default=0)
    benchmark.add_argument("--interval", type=float, default=0.02)
    benchmark.add_argument("--build", action="store_true")
    benchmark.add_argument("--out", default="gpu_learning_output/shipped_report.json")
    benchmark.set_defaults(func=run)

    profiler = sub.add_parser("profile")
    profiler.add_argument("--suite", choices=list(SUITES), default="advanced")
    profiler.add_argument("--experiment", default="divergence")
    profiler.add_argument("--elements", type=int, default=16_777_216)
    profiler.add_argument("--metrics", default=DEFAULT_NCU_METRICS)
    profiler.add_argument("--out", default="gpu_learning_output/ncu_report.json")
    profiler.set_defaults(func=profile)

    regression = sub.add_parser("gate")
    regression.add_argument("--baseline", required=True)
    regression.add_argument("--candidate", required=True)
    regression.add_argument("--max-latency-regression", type=float, default=0.05)
    regression.add_argument("--max-energy-regression", type=float, default=0.03)
    regression.set_defaults(func=gate)

    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
