"""Reproducible command-line entry point for GPU Energy Bench."""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hardware import inventory
from .memory_experiments import execute as execute_memory_experiments
from .registry import evaluate, load_tests
from .rtl_gpu_experiment import execute as execute_rtl_gpu, regenerate_wave
from .runner import run
from .vcd_metrics import analyze_vcd


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _flatten(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
        for key, value in row.items()
    }


def _recommend(rows: list[dict[str, Any]]) -> list[str]:
    advice: list[str] = []
    valid = [r for r in rows if r.get("energy_measurement_valid") and r.get("passed")
             and (r.get("energy_per_gflop") or 0) > 0]
    if not valid:
        return ["Energy results are invalid: use a longer workload or a shorter telemetry interval."]
    if len({(r["kernel"], r["extra"]["measurement_method"]) for r in valid}) > 1:
        return ["Compare results within one kernel and measurement method at a time."]
    best = min(valid, key=lambda r: r.get("energy_per_gflop") or float("inf"))
    advice.append(
        f"Lowest measured compute energy: {best['name']} at "
        f"{best['energy_per_gflop']:.6g} J/GFLOP."
    )
    if best.get("avg_util_gpu") is not None and best["avg_util_gpu"] < 70:
        advice.append("GPU utilization is below 70%; increase batch/problem size or fuse work.")
    advice.append(
        "Compare FP32/FP16/BF16 at equal numerical-quality requirements, then run a power-cap "
        "sweep and select a time/energy Pareto point."
    )
    return advice


def suite(args: argparse.Namespace) -> int:
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Check GPU passthrough, the NVIDIA driver, and nvidia-smi. "
            "Use --device cpu only as a functional smoke test; it cannot measure GPU energy."
        )

    board = args.gpu
    if args.device.startswith("cuda"):
        from .device_match import physical_index
        ordinal = torch.device(args.device).index
        torch.cuda.set_device(args.gpu if ordinal is None else ordinal)
        board = physical_index(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    specs = load_tests(args.config)
    selected = [spec for spec in specs if not args.tests or spec.name in args.tests]
    if not selected:
        raise SystemExit("No tests selected.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    telemetry_dir = outdir / "telemetry"
    telemetry_dir.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []

    for spec in selected:
        metrics, sampler = run(
            spec.kernel, spec.params, device=args.device,
            sample_interval_s=args.interval, gpu_index=board, isolated=True,
        )
        passed, checks = evaluate(spec, metrics.__dict__)
        row = {
            "name": spec.name,
            "passed": passed,
            **metrics.__dict__,
            "checks": [asdict(check) for check in checks],
        }
        row["energy_measurement_valid"] = bool(
            args.device.startswith("cuda") and metrics.extra["energy_measurement_valid"]
        )
        if not row["energy_measurement_valid"]:
            row["energy_j"] = None
            row["energy_per_gflop"] = None
            row["energy_per_work_unit"] = None
            row["avg_power_w"] = None
            row["max_power_w"] = None
        sampler.to_csv(telemetry_dir / f"{spec.name}.csv")
        rows.append(_json_safe(row))
        energy_text = f"{metrics.energy_j:.3f} J" if metrics.energy_j is not None else "energy unavailable"
        print(
            f"{'PASS' if passed else 'FAIL'} {spec.name}: "
            f"{metrics.gflops_per_s:.3f} GFLOP/s, {energy_text} "
            f"({metrics.extra['measurement_sample_count']} valid power samples; "
            f"{metrics.extra['measurement_method']})"
        )

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_scope": {
            "power": "Average board watts from joules divided by elapsed time. Peak readings require samples.",
            "energy": "Isolated NVML cumulative board energy with sampled-power fallback",
            "flops": "algorithmic operation count; not a hardware counter",
            "entropy": "Shannon entropy of a bounded output byte sample; not thermodynamic entropy",
        },
        "hardware": inventory(board),
        "results": rows,
        "recommendations": _recommend(rows),
    }
    if args.vcd:
        report["verilog_switching"] = analyze_vcd(args.vcd)

    (outdir / "report.json").write_text(json.dumps(_json_safe(report), indent=2) + "\n")
    with (outdir / "results.csv").open("w", newline="") as handle:
        flat = [_flatten(row) for row in rows]
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(f"Report: {outdir / 'report.json'}")
    return 0 if all(row["passed"] for row in rows) else 1


def memory_suite(args: argparse.Namespace) -> int:
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Memory-bandwidth results require a visible GPU and working NVML."
        )
    report = execute_memory_experiments(
        device=args.device, gpu_index=args.gpu, interval_s=args.interval,
        size_mb=args.size_mb, repetitions=args.repetitions,
        matmul_size=args.matmul_size, matmul_repetitions=args.matmul_repetitions,
    )
    report["hardware"] = inventory(args.gpu)
    report["measurement_scope"] = {
        "bandwidth": "algorithmic useful/minimum bytes divided by synchronized elapsed time",
        "energy": "NVML board-power integral; valid only with at least two samples",
        "strided_traffic": "useful requested bytes; physical cache-line traffic may be higher",
        "fusion_traffic": "minimum tensor traffic implied by the expression",
    }
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "memory_report.json").write_text(
        json.dumps(_json_safe(report), indent=2) + "\n"
    )
    rows = [_flatten(_json_safe(row)) for row in report["results"]]
    with (outdir / "memory_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    analysis = report["analysis"]
    print(f"Contiguous copy: {analysis['peak_measured_copy_bandwidth_gbps']:.2f} GB/s")
    print(
        f"Roofline ridge: {analysis['roofline_ridge_flop_per_byte']:.2f} FLOP/byte; "
        f"addcmul is {analysis['addcmul_bottleneck']}"
    )
    print(f"Fusion speedup: {analysis['fusion_speedup']:.3f}x")
    print(f"Report: {outdir / 'memory_report.json'}")
    return 0


def rtl_gpu_suite(args: argparse.Namespace) -> int:
    import torch

    vcd_path = Path(args.vcd)
    if args.regenerate:
        vcd_path = regenerate_wave(args.simplestart)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. The VCD can be decoded with the 'vcd' command, "
            "but GPU replay requires a visible CUDA device."
        )
    report = execute_rtl_gpu(
        vcd_path, device=args.device, gpu_index=args.gpu,
        interval_s=args.interval, size_mb=args.size_mb,
        trace_repetitions=args.trace_repetitions,
    )
    report["hardware"] = inventory(args.gpu)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    target = outdir / "rtl_gpu_report.json"
    target.write_text(json.dumps(_json_safe(report), indent=2) + "\n")
    replay = report["gpu_replay"]
    print(
        f"Replayed {replay['extra']['gpu_kernel_launches']} GPU kernels from "
        f"{len(report['rtl_source_model']['operation_sequence'])} VCD events"
    )
    print(f"Effective data movement: {replay['extra']['bandwidth_gbps']:.2f} GB/s")
    print(f"Report: {target}")
    return 0


def main() -> None:
    default_config = Path(__file__).with_name("tests.yaml")
    default_simplestart = Path(__file__).resolve().parents[2] / "simplestart"
    parser = argparse.ArgumentParser(description="Measure GPU performance, power, energy, and output entropy.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Run a configured benchmark suite.")
    run_parser.add_argument("--config", default=str(default_config))
    run_parser.add_argument("--tests", nargs="*", help="Test names; default is all.")
    run_parser.add_argument("--gpu", type=int, default=0)
    run_parser.add_argument("--device", default="cuda")
    run_parser.add_argument("--interval", type=float, default=0.05)
    run_parser.add_argument("--outdir", default="gpu_benchmark_output")
    run_parser.add_argument("--vcd", help="Optional Verilog VCD to include.")
    run_parser.set_defaults(func=suite)

    memory = sub.add_parser(
        "memory", help="Run bandwidth, access-pattern, and fusion experiments."
    )
    memory.add_argument("--gpu", type=int, default=0)
    memory.add_argument("--device", default="cuda")
    memory.add_argument("--interval", type=float, default=0.05)
    memory.add_argument("--size-mb", type=int, default=512)
    memory.add_argument("--repetitions", type=int, default=50)
    memory.add_argument("--matmul-size", type=int, default=4096)
    memory.add_argument("--matmul-repetitions", type=int, default=20)
    memory.add_argument("--outdir", default="gpu_memory_output")
    memory.set_defaults(func=memory_suite)

    rtl = sub.add_parser(
        "rtl-gpu", help="Replay simplestart's Verilog ALU waveform as a GPU workload."
    )
    rtl.add_argument("--simplestart", default=str(default_simplestart))
    rtl.add_argument("--vcd", default=str(default_simplestart / "wave.vcd"))
    rtl.add_argument(
        "--regenerate", action="store_true",
        help="Rebuild alu.sv/sim_main.cpp with Verilator before replay.",
    )
    rtl.add_argument("--gpu", type=int, default=0)
    rtl.add_argument("--device", default="cuda")
    rtl.add_argument("--interval", type=float, default=0.05)
    rtl.add_argument("--size-mb", type=int, default=512)
    rtl.add_argument("--trace-repetitions", type=int, default=100)
    rtl.add_argument("--outdir", default="gpu_rtl_output")
    rtl.set_defaults(func=rtl_gpu_suite)

    info = sub.add_parser("info", help="Print hardware/software inventory.")
    info.add_argument("--gpu", type=int, default=0)
    info.set_defaults(func=lambda args: print(json.dumps(inventory(args.gpu), indent=2)) or 0)

    vcd = sub.add_parser("vcd", help="Analyze RTL switching activity.")
    vcd.add_argument("vcd")
    vcd.set_defaults(func=lambda args: print(json.dumps(analyze_vcd(args.vcd), indent=2)) or 0)

    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
