"""Dependency-free VCD switching report for Verilog energy proxies."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def signal_trace(path: str | Path, signal_name: str) -> list[tuple[int, str]]:
    """Return value changes for a top-level VCD signal."""
    symbols: dict[str, str] = {}
    target_symbols: set[str] = set()
    trace: list[tuple[int, str]] = []
    timestamp = 0
    definitions_done = False
    for raw in Path(path).read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("$var "):
            parts = line.split()
            if len(parts) >= 5:
                symbols[parts[3]] = parts[4]
        elif line.startswith("$enddefinitions"):
            definitions_done = True
            target_symbols = {
                symbol for symbol, name in symbols.items() if name == signal_name
            }
        elif definitions_done and line.startswith("#"):
            try:
                timestamp = int(line[1:])
            except ValueError:
                pass
        elif definitions_done and line and line[0] in "01xXzZ":
            if line[1:] in target_symbols:
                trace.append((timestamp, line[0].lower()))
        elif definitions_done and line and line[0] in "bB":
            parts = line[1:].split()
            if len(parts) == 2 and parts[1] in target_symbols:
                trace.append((timestamp, parts[0].lower()))
    return trace


def alu_operation_trace(path: str | Path) -> list[dict[str, int | str]]:
    """Decode the `op[1:0]` trace used by simplestart/alu.sv."""
    names = {0: "add", 1: "subtract", 2: "and", 3: "xor"}
    operations = []
    for timestamp, bits in signal_trace(path, "op"):
        if set(bits) <= {"0", "1"}:
            code = int(bits, 2)
            operations.append({"time": timestamp, "code": code, "operation": names[code]})
    return operations


def analyze_vcd(path: str | Path) -> dict:
    symbols: dict[str, str] = {}
    last: dict[str, str] = {}
    toggles: Counter[str] = Counter()
    bit_toggles: Counter[str] = Counter()
    changes: Counter[str] = Counter()
    end_time = 0

    for raw in Path(path).read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("$var "):
            parts = line.split()
            if len(parts) >= 5:
                symbols[parts[3]] = parts[4]
        elif line.startswith("#"):
            try:
                end_time = max(end_time, int(line[1:]))
            except ValueError:
                pass
        elif line and line[0] in "01xXzZ":
            value, symbol = line[0].lower(), line[1:]
            _record(symbol, value, symbols, last, toggles, bit_toggles, changes)
        elif line and line[0] in "bB":
            parts = line[1:].split()
            if len(parts) == 2:
                _record(parts[1], parts[0].lower(), symbols, last, toggles, bit_toggles, changes)

    per_signal = {}
    for symbol, name in symbols.items():
        per_signal[name] = {
            "value_changes": changes[symbol],
            "vector_transitions": toggles[symbol],
            "bit_toggles": bit_toggles[symbol],
        }
    return {
        "file": str(path),
        "simulation_end_time": end_time,
        "signals": len(symbols),
        "total_value_changes": sum(changes.values()),
        "total_bit_toggles": sum(bit_toggles.values()),
        "bit_toggles_per_time_unit": (
            sum(bit_toggles.values()) / end_time if end_time else 0.0
        ),
        "per_signal": per_signal,
        "alu_operations": alu_operation_trace(path),
        "note": "Toggle counts are an activity proxy; power requires capacitance, voltage, frequency, and a characterized cell/device model.",
    }


def _record(symbol, value, symbols, last, toggles, bit_toggles, changes):
    if symbol not in symbols:
        return
    if symbol in last and last[symbol] != value:
        changes[symbol] += 1
        if not set(last[symbol] + value) & set("xz"):
            width = max(len(last[symbol]), len(value))
            a = last[symbol].zfill(width)
            b = value.zfill(width)
            bit_toggles[symbol] += sum(x != y for x, y in zip(a, b))
            toggles[symbol] += 1
    last[symbol] = value


def main() -> None:
    parser = argparse.ArgumentParser(description="Report switching activity from a VCD file.")
    parser.add_argument("vcd")
    parser.add_argument("--out")
    args = parser.parse_args()
    report = analyze_vcd(args.vcd)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
