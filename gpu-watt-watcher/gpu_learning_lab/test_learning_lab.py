import json
from argparse import Namespace

from .ncu_parser import parse_ncu_csv, summarize_counters
from .ship import gate
from .tensor_network_lab import _truncation, choose_sweet_spot
from .contraction_path_lab import NETWORKS, benchmark_network
from .quantum_dynamics_lab import (
    apply_two_qubit,
    exact_reference,
    initialize_state,
    random_two_qubit_unitary,
    trotter_evolve,
)


def test_ncu_raw_csv_parser():
    text = """==PROF== Connected
"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"1","vector_add","dram__bytes_read.sum","byte","1,024"
"1","vector_add","launch__registers_per_thread","register/thread","16"
"""
    rows = parse_ncu_csv(text)
    assert len(rows) == 2
    assert rows[0]["Metric Value"] == 1024.0
    summary = summarize_counters(rows)
    assert summary["kernels"]["vector_add"]["dram__bytes_read.sum"]["value"] == 1024.0


def test_regression_gate(tmp_path):
    baseline = {
        "summary": [{
            "experiment": "copy", "variant": "device_to_device",
            "all_correct": True, "latency_us_median": 100.0,
            "estimated_energy_j_median": 10.0,
        }]
    }
    candidate = {
        "summary": [{
            "experiment": "copy", "variant": "device_to_device",
            "all_correct": True, "latency_us_median": 102.0,
            "estimated_energy_j_median": 10.1,
        }]
    }
    base_path = tmp_path / "base.json"
    candidate_path = tmp_path / "candidate.json"
    base_path.write_text(json.dumps(baseline))
    candidate_path.write_text(json.dumps(candidate))
    args = Namespace(
        baseline=str(base_path), candidate=str(candidate_path),
        max_latency_regression=0.05, max_energy_regression=0.03,
    )
    assert gate(args) == 0


def test_truncation_rank_and_sweet_spot():
    import torch

    singular = torch.tensor([1.0, 0.1, 0.01])
    rank, error, entropy = _truncation(singular, tolerance=0.11)
    assert rank == 1
    assert error < 0.11
    assert entropy > 0
    rows = [
        {"max_bond": 8, "accumulated_discarded_weight": 0.2,
         "latency_s_per_run": 1.0, "joules_per_run": 5.0},
        {"max_bond": 16, "accumulated_discarded_weight": 1e-4,
         "latency_s_per_run": 2.0, "joules_per_run": 4.0},
        {"max_bond": 32, "accumulated_discarded_weight": 0.0,
         "latency_s_per_run": 3.0, "joules_per_run": 6.0},
    ]
    assert choose_sweet_spot(rows, 1e-3, "energy")["max_bond"] == 16


def test_contraction_optimizer_avoids_outer_product():
    import torch

    rows = benchmark_network(
        NETWORKS["mps_scrambled"], [4], 2, ["left", "greedy", "dp"],
        torch.float32, "float32", torch.device("cpu"),
        repetitions=1, warmup=0, gpu=0, interval=0.1, reuse_count=100,
        max_intermediate_bytes=1024**3,
    )
    by_strategy = {row["strategy"]: row for row in rows}
    assert all(row["correct"] for row in rows)
    assert (
        by_strategy["greedy"]["largest_intermediate_elements"]
        < by_strategy["left"]["largest_intermediate_elements"]
    )
    assert (
        by_strategy["greedy"]["estimated_flops"]
        < by_strategy["left"]["estimated_flops"]
    )


def test_arbitrary_quantum_legs_and_trotter_convergence():
    import torch

    device = torch.device("cpu")
    state = torch.zeros((2, 2, 2), dtype=torch.complex64)
    state[1, 0, 0] = 1
    cnot = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=torch.complex64,
    ).reshape(2, 2, 2, 2)
    result = apply_two_qubit(state, cnot, (0, 2))
    assert result[1, 0, 1] == 1
    unitary = random_two_qubit_unitary(torch.complex64, device, 2026).reshape(4, 4)
    assert torch.allclose(
        unitary.mH @ unitary, torch.eye(4, dtype=torch.complex64), atol=2e-5
    )

    initial = initialize_state(3, "plus", torch.complex64, device, 7)
    exact = exact_reference(initial, 8, 0.4, 1.0, 0.8, 1.2, 0.3, True, 7)
    coarse = trotter_evolve(initial, 2, 0.4, 1.0, 0.8, 1.2, 0.3, 2, False, True, 7)
    fine = trotter_evolve(initial, 8, 0.4, 1.0, 0.8, 1.2, 0.3, 2, False, True, 7)
    coarse_error = 1 - torch.vdot(exact.reshape(-1), coarse.reshape(-1)).abs().square()
    fine_error = 1 - torch.vdot(exact.reshape(-1), fine.reshape(-1)).abs().square()
    assert fine_error < coarse_error
