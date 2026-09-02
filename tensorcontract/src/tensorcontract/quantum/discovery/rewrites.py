"""Verified exact rewrites and guarded approximate rewrite application."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np


EquivalenceType = Literal["exact_unitary", "global_phase", "task_approximate"]


@dataclass
class RewriteRule:
    rule_id: str
    description: str
    precondition: Callable[..., bool]
    apply: Callable[..., Any]
    equivalence_type: EquivalenceType
    error_bound: float | None

    def __post_init__(self) -> None:
        if self.equivalence_type == "task_approximate" and self.error_bound is None:
            raise ValueError("approximate rewrite rules require a documented error bound")
        if self.error_bound is not None and self.error_bound < 0:
            raise ValueError("rewrite error bound cannot be negative")


def _rebuild(circuit, data):
    output = circuit.copy_empty_like()
    for item in data:
        output.append(item.operation, item.qubits, item.clbits)
    output.global_phase = circuit.global_phase
    return output


def cancel_inverse_pairs(circuit):
    inverse = {"x": "x", "y": "y", "z": "z", "h": "h", "cx": "cx", "s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}
    stack = []
    for item in circuit.data:
        if stack:
            previous = stack[-1]
            same_wires = previous.qubits == item.qubits and previous.clbits == item.clbits
            if same_wires and inverse.get(previous.operation.name) == item.operation.name:
                stack.pop()
                continue
        stack.append(item)
    return _rebuild(circuit, stack)


def commute_disjoint_gates(circuit):
    data = list(circuit.data)
    for index in range(len(data) - 1):
        left = set(data[index].qubits)
        right = set(data[index + 1].qubits)
        if left.isdisjoint(right):
            data[index], data[index + 1] = data[index + 1], data[index]
            break
    return _rebuild(circuit, data)


def fuse_compatible_single_qubit_blocks(circuit):
    """Use Qiskit's exact optimizer, retaining a Clifford+T basis."""
    from qiskit import transpile
    return transpile(circuit, basis_gates=["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "cx"], optimization_level=3, seed_transpiler=0)


def circuits_equivalent_up_to_global_phase(left, right, *, atol: float = 1e-10) -> bool:
    from qiskit.quantum_info import Operator
    a = Operator(left).data
    b = Operator(right).data
    overlap = np.trace(a.conj().T @ b)
    if abs(overlap) == 0: return False
    # b = phase * a, so remove phase from b.
    phase = overlap / abs(overlap)
    return bool(np.allclose(a, np.conjugate(phase) * b, atol=atol, rtol=0.0))


def validate_rewrite(rule: RewriteRule, circuit, *, exact_path: bool = True) -> bool:
    if exact_path and rule.equivalence_type == "task_approximate":
        raise ValueError("approximate rewrite cannot enter an exact validation path")
    if not rule.precondition(circuit):
        raise ValueError(f"rewrite precondition failed: {rule.rule_id}")
    rewritten = rule.apply(circuit)
    if rule.equivalence_type in {"exact_unitary", "global_phase"}:
        return circuits_equivalent_up_to_global_phase(circuit, rewritten)
    return True


def apply_rewrite(rule: RewriteRule, circuit, *, exact_path: bool = False):
    if exact_path and not validate_rewrite(rule, circuit, exact_path=True):
        raise ValueError("exact rewrite failed unitary validation")
    if not rule.precondition(circuit):
        raise ValueError("rewrite precondition failed")
    return rule.apply(circuit)


EXACT_REWRITE_LIBRARY = (
    RewriteRule("cancel_inverse_pairs", "Cancel adjacent inverse gates on identical wires.", lambda circuit: True, cancel_inverse_pairs, "exact_unitary", 0.0),
    RewriteRule("commute_disjoint", "Swap the first adjacent pair acting on disjoint wires.", lambda circuit: True, commute_disjoint_gates, "exact_unitary", 0.0),
    RewriteRule("fuse_single_qubit", "Fuse compatible one-qubit Clifford+T blocks with Qiskit optimization.", lambda circuit: True, fuse_compatible_single_qubit_blocks, "global_phase", 0.0),
)


def introduce_ancilla(circuit, *, permitted: bool):
    if not permitted: raise ValueError("ancilla introduction is disabled by the resource budget")
    from qiskit import AncillaRegister
    output = circuit.copy()
    output.add_register(AncillaRegister(1, "work"))
    return output


def remove_idle_ancillas(circuit):
    active = {qubit for item in circuit.data for qubit in item.qubits}
    if any(qubit in active for qubit in getattr(circuit, "ancillas", ())):
        raise ValueError("cannot remove an active ancilla")
    from qiskit import QuantumCircuit
    data_qubits = [qubit for qubit in circuit.qubits if qubit not in getattr(circuit, "ancillas", ())]
    output = QuantumCircuit(len(data_qubits), circuit.num_clbits)
    mapping = {qubit: output.qubits[index] for index, qubit in enumerate(data_qubits)}
    for item in circuit.data:
        output.append(item.operation, [mapping[q] for q in item.qubits], item.clbits)
    return output

