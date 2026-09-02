#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from tensorcontract.quantum.discovery.benchmarks import write_benchmark_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CPU-only Stage 10 resource-screening benchmarks.")
    parser.add_argument("--output", type=Path, default=Path("results/stage10"))
    args = parser.parse_args()
    for name, path in write_benchmark_outputs(args.output).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

