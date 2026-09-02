"""Tensor-leg multiqubit dynamics for the XYZ Hamiltonian."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import torch

from gpu_energy_bench.telemetry import TelemetrySampler


def paulis(dtype: torch.dtype, device: torch.device):
    identity = torch.eye(2, dtype=dtype, device=device)
    x = torch.tensor([[0, 1], [1, 0]], dtype=dtype, device=device)
    y = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype, device=device)
    z = torch.tensor([[1, 0], [0, -1]], dtype=dtype, device=device)
    return identity, x, y, z


def initialize_state(qubits: int, kind: str, dtype: torch.dtype,
                     device: torch.device, seed: int) -> torch.Tensor:
    shape = (2,) * qubits
    if kind == "zero":
        state = torch.zeros(shape, dtype=dtype, device=device)
        state[(0,) * qubits] = 1
    elif kind == "plus":
        state = torch.ones(shape, dtype=dtype, device=device)
        state /= math.sqrt(2**qubits)
    elif kind == "ghz":
        state = torch.zeros(shape, dtype=dtype, device=device)
        state[(0,) * qubits] = 1 / math.sqrt(2)
        state[(1,) * qubits] = 1 / math.sqrt(2)
    elif kind == "random":
        generator = torch.Generator(device=device).manual_seed(seed)
        state = torch.randn(shape, dtype=dtype, device=device, generator=generator)
        state /= torch.linalg.norm(state)
    else:
        raise ValueError(kind)
    return state


def apply_one_qubit(state: torch.Tensor, gate: torch.Tensor,
                    leg: int) -> torch.Tensor:
    """Apply a 2x2 gate to any physical leg."""
    moved = state.movedim(leg, 0)
    updated = gate @ moved.reshape(2, -1)
    return updated.reshape_as(moved).movedim(0, leg)


def apply_two_qubit(state: torch.Tensor, gate: torch.Tensor,
                    legs: tuple[int, int]) -> torch.Tensor:
    """Apply gate[out_a,out_b,in_a,in_b] to two arbitrary physical legs."""
    first, second = legs
    if first == second:
        raise ValueError("Two-qubit legs must be distinct.")
    moved = state.movedim((first, second), (0, 1))
    updated = gate.reshape(4, 4) @ moved.reshape(4, -1)
    return updated.reshape_as(moved).movedim((0, 1), (first, second))


def xyz_terms(jx: float, jy: float, jz: float, hz: float,
              dtype: torch.dtype, device: torch.device):
    identity, x, y, z = paulis(dtype, device)
    bond = (
        jx * torch.kron(x, x)
        + jy * torch.kron(y, y)
        + jz * torch.kron(z, z)
    )
    return bond, hz * z, identity


def unitary_from_hermitian(operator: torch.Tensor, dt: float,
                           rank: int) -> torch.Tensor:
    return torch.matrix_exp((-1j * dt) * operator).reshape((2,) * (2 * rank))


def random_two_qubit_unitary(dtype: torch.dtype, device: torch.device,
                             seed: int) -> torch.Tensor:
    # Same deterministic pseudo-random Pauli-rotation sequence as quantum_xyz.cu.
    identity, x, y, z = paulis(dtype, device)
    basis = [identity, x, y, z]
    state = seed & 0xFFFFFFFF

    def draw() -> int:
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return state

    unitary = torch.eye(4, dtype=dtype, device=device)
    for _ in range(6):
        first, second = draw() % 4, draw() % 4
        if first == 0 and second == 0:
            second = 3
        angle = ((draw() >> 8) & 0xFFFF) / 65535.0 * 2.0 * math.pi
        pauli_product = torch.kron(basis[first], basis[second])
        unitary = torch.matrix_exp(-1j * angle * pauli_product) @ unitary
    return unitary.reshape(2, 2, 2, 2)


def random_gate_pairs(qubits: int) -> list[tuple[int, int]]:
    pairs = []
    if qubits >= 2:
        pairs.append((max(0, qubits // 3 - 1), max(1, qubits // 3)))
    if qubits >= 6:
        pairs.append((2 * qubits // 3 - 1, 2 * qubits // 3))
    return list(dict.fromkeys(pairs))


def trotter_evolve(
    initial: torch.Tensor, steps: int, total_time: float,
    jx: float, jy: float, jz: float, hz: float, order: int,
    periodic: bool, random_middle: bool, seed: int,
) -> torch.Tensor:
    qubits = initial.ndim
    dtype, device = initial.dtype, initial.device
    dt = total_time / steps
    bond_h, field_h, _ = xyz_terms(jx, jy, jz, hz, dtype, device)
    bond_full = unitary_from_hermitian(bond_h, dt, 2)
    bond_half = unitary_from_hermitian(bond_h, dt / 2, 2)
    field_full = unitary_from_hermitian(field_h, dt, 1)
    field_half = unitary_from_hermitian(field_h, dt / 2, 1)
    bonds = [(site, site + 1) for site in range(qubits - 1)]
    if periodic and qubits > 2:
        bonds.append((qubits - 1, 0))
    even = bonds[::2]
    odd = bonds[1::2]
    random_pairs = random_gate_pairs(qubits)
    random_gates = [
        random_two_qubit_unitary(dtype, device, seed + i)
        for i in range(len(random_pairs))
    ]

    state = initial.clone()
    for step in range(steps):
        if order == 1:
            for leg in range(qubits):
                state = apply_one_qubit(state, field_full, leg)
            for pair in even:
                state = apply_two_qubit(state, bond_full, pair)
            for pair in odd:
                state = apply_two_qubit(state, bond_full, pair)
        elif order == 2:
            for leg in range(qubits):
                state = apply_one_qubit(state, field_half, leg)
            for pair in even:
                state = apply_two_qubit(state, bond_half, pair)
            for pair in odd:
                state = apply_two_qubit(state, bond_full, pair)
            for pair in reversed(even):
                state = apply_two_qubit(state, bond_half, pair)
            for leg in range(qubits):
                state = apply_one_qubit(state, field_half, leg)
        else:
            raise ValueError("Trotter order must be 1 or 2.")
        if random_middle and step == steps // 2 - 1:
            for pair, gate in zip(random_pairs, random_gates):
                state = apply_two_qubit(state, gate, pair)
    return state


def apply_hamiltonian(
    state: torch.Tensor, jx: float, jy: float, jz: float, hz: float,
    periodic: bool,
) -> torch.Tensor:
    qubits = state.ndim
    bond_h, field_h, _ = xyz_terms(jx, jy, jz, hz, state.dtype, state.device)
    result = torch.zeros_like(state)
    for leg in range(qubits):
        result += apply_one_qubit(state, field_h, leg)
    bonds = [(site, site + 1) for site in range(qubits - 1)]
    if periodic and qubits > 2:
        bonds.append((qubits - 1, 0))
    for pair in bonds:
        result += apply_two_qubit(state, bond_h.reshape(2, 2, 2, 2), pair)
    return result


def exact_reference(
    initial: torch.Tensor, steps: int, total_time: float,
    jx: float, jy: float, jz: float, hz: float,
    random_middle: bool, seed: int,
) -> torch.Tensor:
    """Dense exact evolution for small open systems, including the middle layer."""
    qubits = initial.ndim
    dimension = 2**qubits
    basis = torch.eye(dimension, dtype=initial.dtype, device=initial.device)
    columns = []
    for column in range(dimension):
        vector = basis[:, column].reshape((2,) * qubits)
        columns.append(
            apply_hamiltonian(vector, jx, jy, jz, hz, periodic=False).reshape(-1)
        )
    hamiltonian = torch.stack(columns, dim=1)
    middle_step = steps // 2
    before = total_time * middle_step / steps
    after = total_time - before
    state = torch.matrix_exp(-1j * before * hamiltonian) @ initial.reshape(-1)
    state = state.reshape_as(initial)
    if random_middle:
        for i, pair in enumerate(random_gate_pairs(qubits)):
            state = apply_two_qubit(
                state, random_two_qubit_unitary(initial.dtype, initial.device, seed + i),
                pair,
            )
    state = torch.matrix_exp(-1j * after * hamiltonian) @ state.reshape(-1)
    return state.reshape_as(initial)


def diagnostics(state: torch.Tensor, jx: float, jy: float, jz: float,
                hz: float, periodic: bool) -> dict[str, float]:
    flat = state.reshape(-1)
    norm = float(torch.linalg.norm(flat).item())
    h_state = apply_hamiltonian(state, jx, jy, jz, hz, periodic)
    energy = float(torch.vdot(flat, h_state.reshape(-1)).real.item())
    cut = state.ndim // 2
    singular = torch.linalg.svdvals(
        state.reshape(2**cut, 2 ** (state.ndim - cut))
    ).double()
    weights = singular.square()
    weights /= weights.sum()
    weights = weights[weights > 0]
    entropy = float((-(weights * torch.log2(weights))).sum().item())
    return {
        "state_norm": norm,
        "norm_error": abs(norm - 1.0),
        "energy_expectation": energy,
        "middle_cut_entropy_bits": entropy,
    }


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
        elapsed = begin.elapsed_time(end) / 1000
        samples = len(sampler.samples)
        energy = sampler.energy_joules() if samples >= 2 else None
        peak = torch.cuda.max_memory_allocated(device)
    else:
        started = time.perf_counter()
        for _ in range(repetitions):
            output = operation()
        elapsed = time.perf_counter() - started
        samples, energy, peak = 0, None, None
    return output, elapsed, energy, peak, samples


def benchmark_torch(args: argparse.Namespace) -> list[dict[str, Any]]:
    device = torch.device(args.device)
    dtype = torch.complex64 if args.dtype == "complex64" else torch.complex128
    rows = []
    for qubits in args.qubits:
        state_bytes = 2**qubits * torch.empty((), dtype=dtype).element_size()
        for steps in args.steps:
            initial = initialize_state(qubits, args.initial, dtype, device, args.seed)
            operation = lambda: trotter_evolve(
                initial, steps, args.total_time, args.jx, args.jy, args.jz,
                args.hz, args.order, args.periodic, args.random_middle, args.seed,
            )
            output, elapsed, energy, peak, samples = _timed(
                device, operation, args.repetitions, args.warmup,
                args.gpu, args.interval,
            )
            diag = diagnostics(
                output, args.jx, args.jy, args.jz, args.hz, args.periodic
            )
            exact_error = None
            if qubits <= args.exact_max_qubits and not args.periodic:
                exact = exact_reference(
                    initial, steps, args.total_time, args.jx, args.jy, args.jz,
                    args.hz, args.random_middle, args.seed,
                )
                phase = torch.vdot(exact.reshape(-1), output.reshape(-1))
                fidelity = float(phase.abs().square().item())
                exact_error = max(0.0, 1.0 - fidelity)
            bonds = qubits if args.periodic and qubits > 2 else qubits - 1
            gates_per_step = (
                qubits + bonds if args.order == 1
                else 2 * qubits + 2 * math.ceil(bonds / 2) + math.floor(bonds / 2)
            )
            random_gate_count = len(random_gate_pairs(qubits)) if args.random_middle else 0
            gate_applications = steps * gates_per_step + random_gate_count
            minimum_bytes = 2 * state_bytes * gate_applications * args.repetitions
            rows.append({
                "backend": "torch", "qubits": qubits, "trotter_steps": steps,
                "dt": args.total_time / steps, "order": args.order,
                "initial_state": args.initial, "random_middle": args.random_middle,
                "gate_applications_per_run": gate_applications,
                "state_bytes": state_bytes, "minimum_bytes": minimum_bytes,
                "elapsed_s": elapsed,
                "latency_s_per_run": elapsed / args.repetitions,
                "effective_state_bandwidth_gbps": minimum_bytes / elapsed / 1e9,
                "energy_j": energy,
                "joules_per_run": energy / args.repetitions if energy is not None else None,
                "energy_scope": "steady_state_evolution_only",
                "peak_memory_bytes": peak, "telemetry_samples": samples,
                "exact_infidelity": exact_error,
                **diag,
            })
    return rows


def benchmark_native(args: argparse.Namespace) -> list[dict[str, Any]]:
    binary = Path(__file__).parent / "cuda" / "quantum_xyz"
    if args.build_native:
        subprocess.run(["make", "quantum_xyz"], cwd=binary.parent, check=True)
    if not binary.exists():
        raise SystemExit(f"Missing {binary}; use --build-native.")
    rows = []
    for qubits in args.qubits:
        for steps in args.steps:
            command = [
                str(binary), "--qubits", str(qubits), "--steps", str(steps),
                "--total-time", str(args.total_time), "--jx", str(args.jx),
                "--jy", str(args.jy), "--jz", str(args.jz), "--hz", str(args.hz),
                "--order", str(args.order), "--initial", args.initial,
                "--repetitions", str(args.repetitions),
                "--warmup", str(args.warmup), "--seed", str(args.seed),
            ]
            if args.periodic:
                command.append("--periodic")
            if args.random_middle:
                command.append("--random-middle")
            sampler = TelemetrySampler(index=args.gpu, interval_s=args.interval)
            sampler.start()
            proc = subprocess.run(command, capture_output=True, text=True)
            sampler.stop()
            if proc.returncode:
                raise RuntimeError(proc.stderr.strip())
            payload = next(
                json.loads(line) for line in proc.stdout.splitlines()
                if line.startswith("{")
            )
            energy = sampler.energy_joules() if len(sampler.samples) >= 2 else None
            payload.update({
                "backend": "cuda_native", "energy_j": energy,
                "joules_per_run": (
                    energy / args.repetitions if energy is not None else None
                ),
                "telemetry_samples": len(sampler.samples),
                "energy_scope": "native_process_end_to_end",
            })
            rows.append(payload)
    return rows


def choose_trotter_steps(rows: list[dict[str, Any]], max_infidelity: float,
                         max_observable_error: float,
                         objective: str) -> list[dict[str, Any]]:
    """Choose the cheapest converged PyTorch step count for each qubit size."""
    groups: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(
            (row["backend"], row["qubits"], row["order"]), []
        ).append(row)
    choices = []
    for (backend, qubits, order), candidates in groups.items():
        candidates = sorted(candidates, key=lambda row: row["trotter_steps"])
        reference = candidates[-1]
        feasible = []
        for row in candidates:
            if row.get("exact_infidelity") is not None:
                error = row["exact_infidelity"]
                criterion = "exact_infidelity"
                limit = max_infidelity
            elif row.get("energy_expectation") is not None:
                energy_scale = max(1.0, abs(reference["energy_expectation"]))
                energy_error = abs(
                    row["energy_expectation"] - reference["energy_expectation"]
                ) / energy_scale
                entropy_error = abs(
                    row["middle_cut_entropy_bits"]
                    - reference["middle_cut_entropy_bits"]
                )
                error = max(energy_error, entropy_error)
                criterion = "observable_convergence_vs_finest_step"
                limit = max_observable_error
            else:
                continue
            if error <= limit and row.get("norm_error", math.inf) < 1e-3:
                feasible.append((row, error, criterion))
        metric = "joules_per_run" if objective == "energy" else "latency_s_per_run"
        if metric == "joules_per_run" and not any(
            item[0].get(metric) is not None for item in feasible
        ):
            metric = "latency_s_per_run"
        feasible = [item for item in feasible if item[0].get(metric) is not None]
        if feasible:
            row, error, criterion = min(feasible, key=lambda item: item[0][metric])
            choices.append({
                "backend": backend, "qubits": qubits, "order": order,
                "trotter_steps": row["trotter_steps"], "dt": row["dt"],
                "accuracy_criterion": criterion, "accuracy_value": error,
                "selection_metric": metric, "selection_value": row[metric],
            })
    return choices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["torch", "native", "both"], default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dtype", choices=["complex64", "complex128"], default="complex64")
    parser.add_argument("--qubits", nargs="+", type=int, default=[12, 16, 20])
    parser.add_argument("--steps", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--total-time", type=float, default=1.0)
    parser.add_argument("--jx", type=float, default=1.0)
    parser.add_argument("--jy", type=float, default=0.8)
    parser.add_argument("--jz", type=float, default=1.2)
    parser.add_argument("--hz", type=float, default=0.3)
    parser.add_argument("--order", type=int, choices=[1, 2], default=2)
    parser.add_argument("--periodic", action="store_true")
    parser.add_argument("--random-middle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--initial", choices=["zero", "plus", "ghz", "random"], default="plus")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--interval", type=float, default=0.02)
    parser.add_argument("--exact-max-qubits", type=int, default=8)
    parser.add_argument("--max-infidelity", type=float, default=1e-4)
    parser.add_argument("--max-observable-error", type=float, default=1e-3)
    parser.add_argument("--objective", choices=["energy", "latency"], default="energy")
    parser.add_argument("--build-native", action="store_true")
    parser.add_argument("--out", default="gpu_learning_output/quantum_xyz_report.json")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu --backend torch for validation.")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.gpu)
    rows = []
    if args.backend in {"torch", "both"}:
        rows.extend(benchmark_torch(args))
    if args.backend in {"native", "both"}:
        rows.extend(benchmark_native(args))
    report = {
        "configuration": vars(args),
        "results": rows,
        "recommended_trotter_steps": choose_trotter_steps(
            rows, args.max_infidelity, args.max_observable_error, args.objective
        ),
    }
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    with target.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "report": str(target), "measurements": len(rows),
        "recommended_trotter_steps": report["recommended_trotter_steps"],
    }, indent=2))


if __name__ == "__main__":
    main()
