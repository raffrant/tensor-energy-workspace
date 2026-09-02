"""Generate a CUDA-calibrated or explicitly analytical device profile."""

from __future__ import annotations

import argparse
from pathlib import Path

from tensorcontract.device_profile import generate_device_profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/device-profile.json"),
    )
    parser.add_argument("--dtype", choices=("float16", "float32", "float64"), default="float32")
    parser.add_argument(
        "--analytical-only",
        action="store_true",
        help="do not probe CUDA; write explicit analytical fallback records",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    arguments = parser.parse_args()

    profile = generate_device_profile(
        dtype=arguments.dtype,
        warmup=arguments.warmup,
        repeats=arguments.repeats,
        prefer_cuda=not arguments.analytical_only,
    )
    profile.write_json(arguments.output)
    print("profile:", arguments.output)
    print("mode:", profile.generation_mode)
    print("gpu:", profile.gpu_name or "unavailable")
    print("compute capability:", profile.compute_capability or "unavailable")
    print("CUDA:", profile.cuda_version or "unavailable")
    print("records:", len(profile.records))
    print("stable hash:", profile.stable_hash)
    if not profile.calibrated:
        print("calibration status: uncalibrated analytical estimates")


if __name__ == "__main__":
    main()
