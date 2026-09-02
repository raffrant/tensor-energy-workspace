"""Typed circuit grammar and deterministic genome mutation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class CircuitBlock(Protocol):
    def build(self, n_qubits: int): ...
    def parameters(self) -> list[Any]: ...
    def metadata(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class BlockSpec:
    block_type: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CliffordBlock:
    operations: tuple[tuple[str, tuple[int, ...]], ...]

    def build(self, n_qubits: int):
        from qiskit import QuantumCircuit
        circuit = QuantumCircuit(n_qubits)
        allowed = {"h", "s", "sdg", "x", "y", "z", "cx"}
        for gate, qubits in self.operations:
            if gate not in allowed:
                raise ValueError(f"unsupported Clifford gate {gate}")
            if any(index < 0 or index >= n_qubits for index in qubits):
                raise ValueError("Clifford operation references an invalid qubit")
            getattr(circuit, gate)(*qubits)
        return circuit

    def parameters(self) -> list[Any]: return []
    def metadata(self) -> dict[str, Any]: return {"block_type": "clifford", "exact": True}


@dataclass(frozen=True)
class EntanglingBlock:
    pattern: str
    center: int = 0
    graph_edges: tuple[tuple[int, int], ...] = ()

    def edges(self, n_qubits: int) -> list[tuple[int, int]]:
        if self.pattern == "linear": return [(i, i + 1) for i in range(n_qubits - 1)]
        if self.pattern == "ring": return [(i, i + 1) for i in range(n_qubits - 1)] + ([(n_qubits - 1, 0)] if n_qubits > 2 else [])
        if self.pattern == "star": return [(self.center, i) for i in range(n_qubits) if i != self.center]
        if self.pattern == "problem_graph": return list(self.graph_edges)
        raise ValueError("entangling pattern must be linear, ring, star, or problem_graph")

    def build(self, n_qubits: int):
        from qiskit import QuantumCircuit
        circuit = QuantumCircuit(n_qubits)
        for control, target in self.edges(n_qubits):
            if control == target or min(control, target) < 0 or max(control, target) >= n_qubits:
                raise ValueError("entangling edge violates qubit connectivity")
            circuit.cx(control, target)
        return circuit

    def parameters(self) -> list[Any]: return []
    def metadata(self) -> dict[str, Any]: return {"block_type": "entangling", "pattern": self.pattern}


@dataclass(frozen=True)
class FermionicGivensBlock:
    qubit_a: int
    qubit_b: int
    parameter_name: str

    def build(self, n_qubits: int):
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter
        from qiskit.circuit.library import XXPlusYYGate
        if self.qubit_a == self.qubit_b or min(self.qubit_a, self.qubit_b) < 0 or max(self.qubit_a, self.qubit_b) >= n_qubits:
            raise ValueError("invalid Givens qubit pair")
        circuit = QuantumCircuit(n_qubits)
        circuit.append(XXPlusYYGate(Parameter(self.parameter_name)), [self.qubit_a, self.qubit_b])
        return circuit

    def parameters(self) -> list[Any]:
        from qiskit.circuit import Parameter
        return [Parameter(self.parameter_name)]

    def metadata(self) -> dict[str, Any]:
        return {"block_type": "fermionic_givens", "particle_number_preserved": True, "mapping": "occupation_qubits"}


@dataclass(frozen=True)
class ExcitationBlock:
    occupied: tuple[int, ...]
    virtual: tuple[int, ...]
    parameter_name: str

    def build(self, n_qubits: int):
        if len(self.occupied) != len(self.virtual) or len(self.occupied) not in {1, 2}:
            raise ValueError("only one- and two-body excitation templates are supported")
        if len(set(self.occupied + self.virtual)) != 2 * len(self.occupied):
            raise ValueError("excitation orbitals must be distinct")
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter
        from qiskit.circuit.library import XXPlusYYGate
        circuit = QuantumCircuit(n_qubits)
        angle = Parameter(self.parameter_name)
        for source, target in zip(self.occupied, self.virtual):
            if min(source, target) < 0 or max(source, target) >= n_qubits:
                raise ValueError("excitation references invalid qubit")
            circuit.append(XXPlusYYGate(angle / len(self.occupied)), [source, target])
        return circuit

    def parameters(self) -> list[Any]:
        from qiskit.circuit import Parameter
        return [Parameter(self.parameter_name)]

    def metadata(self) -> dict[str, Any]:
        return {
            "block_type": "excitation",
            "body_order": len(self.occupied),
            "particle_number_preserved": True,
            "spin_symmetry_preserved": False,
            "limitation": "two-body block is a paired Givens template, not a general fermionic double excitation",
        }


@dataclass(frozen=True)
class QPEPreparationBlock:
    occupied_orbitals: tuple[int, ...]

    def build(self, n_qubits: int):
        from qiskit import QuantumCircuit
        circuit = QuantumCircuit(n_qubits)
        for orbital in self.occupied_orbitals:
            if not 0 <= orbital < n_qubits: raise ValueError("invalid occupied orbital")
            circuit.x(orbital)
        return circuit

    def parameters(self) -> list[Any]: return []
    def metadata(self) -> dict[str, Any]: return {"block_type": "qpe_preparation", "full_qpe": False, "particle_number_preserved": True}


@dataclass(frozen=True)
class MeasurementAndFeedForwardBlock:
    enabled: bool = False

    def build(self, n_qubits: int):
        if not self.enabled:
            raise ValueError("measurement/feed-forward blocks are disabled by default")
        from qiskit import QuantumCircuit
        circuit = QuantumCircuit(n_qubits, n_qubits)
        circuit.measure(range(n_qubits), range(n_qubits))
        return circuit

    def parameters(self) -> list[Any]: return []
    def metadata(self) -> dict[str, Any]: return {"block_type": "measurement_feed_forward", "requires_mid_circuit_measurement": True}


def block_from_spec(spec: BlockSpec) -> CircuitBlock:
    config = dict(spec.config)
    if spec.block_type == "clifford":
        operations = tuple((item[0], tuple(item[1])) for item in config["operations"])
        return CliffordBlock(operations)
    if spec.block_type == "entangling":
        return EntanglingBlock(config["pattern"], config.get("center", 0), tuple(tuple(edge) for edge in config.get("graph_edges", ())))
    if spec.block_type == "fermionic_givens": return FermionicGivensBlock(**config)
    if spec.block_type == "excitation": return ExcitationBlock(tuple(config["occupied"]), tuple(config["virtual"]), config["parameter_name"])
    if spec.block_type == "qpe_preparation": return QPEPreparationBlock(tuple(config["occupied_orbitals"]))
    if spec.block_type == "measurement_feed_forward": return MeasurementAndFeedForwardBlock(**config)
    raise ValueError(f"unknown block type {spec.block_type}")


@dataclass
class AlgorithmGenome:
    n_qubits: int
    blocks: list[BlockSpec]
    continuous_parameters: dict[str, float]
    task_family: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_qubits < 1 or not self.task_family:
            raise ValueError("genome requires positive qubits and a task family")
        if any(not math.isfinite(value) for value in self.continuous_parameters.values()):
            raise ValueError("continuous parameters must be finite")

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "n_qubits": self.n_qubits,
            "blocks": [{"block_type": block.block_type, "config": block.config} for block in self.blocks],
            "continuous_parameters": dict(sorted(self.continuous_parameters.items())),
            "task_family": self.task_family,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, payload: str) -> "AlgorithmGenome":
        raw = json.loads(payload)
        raw["blocks"] = [BlockSpec(item["block_type"], item.get("config", {})) for item in raw["blocks"]]
        return cls(**raw)

    @property
    def genome_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    def build(self):
        from qiskit import QuantumCircuit
        circuit = QuantumCircuit(self.n_qubits)
        for spec in self.blocks:
            circuit.compose(block_from_spec(spec).build(self.n_qubits), inplace=True)
        mapping = {parameter: self.continuous_parameters[parameter.name] for parameter in circuit.parameters if parameter.name in self.continuous_parameters}
        return circuit.assign_parameters(mapping) if mapping else circuit

    def validate(self, *, connectivity: set[tuple[int, int]] | None = None, synthesis_budget=None, target=None) -> list[str]:
        reasons = []
        try:
            circuit = self.build()
        except Exception as error:
            return [str(error)]
        if connectivity is not None:
            allowed = {tuple(edge) for edge in connectivity} | {(b, a) for a, b in connectivity}
            for instruction in circuit.data:
                if len(instruction.qubits) == 2:
                    edge = tuple(circuit.find_bit(q).index for q in instruction.qubits)
                    if edge not in allowed: reasons.append(f"connectivity violation: {edge}")
        if synthesis_budget is not None:
            from .resources import CliffordTTarget
            from .synthesis import QiskitCliffordTSynthesizer
            result = QiskitCliffordTSynthesizer().synthesize(circuit, synthesis_budget, target or CliffordTTarget())
            reasons.extend(result.rejection_reasons)
        return reasons


def add_block(genome: AlgorithmGenome, block: BlockSpec, index: int | None = None) -> AlgorithmGenome:
    blocks = list(genome.blocks); blocks.insert(len(blocks) if index is None else index, block)
    return AlgorithmGenome(genome.n_qubits, blocks, dict(genome.continuous_parameters), genome.task_family, dict(genome.metadata))


def remove_block(genome: AlgorithmGenome, index: int) -> AlgorithmGenome:
    blocks = list(genome.blocks); blocks.pop(index)
    return AlgorithmGenome(genome.n_qubits, blocks, dict(genome.continuous_parameters), genome.task_family, dict(genome.metadata))


def replace_block(genome: AlgorithmGenome, index: int, block: BlockSpec) -> AlgorithmGenome:
    blocks = list(genome.blocks); blocks[index] = block
    return AlgorithmGenome(genome.n_qubits, blocks, dict(genome.continuous_parameters), genome.task_family, dict(genome.metadata))


def modify_entangling_topology(genome: AlgorithmGenome, index: int, pattern: str) -> AlgorithmGenome:
    old = genome.blocks[index]
    if old.block_type != "entangling": raise ValueError("selected block is not entangling")
    return replace_block(genome, index, BlockSpec("entangling", {**old.config, "pattern": pattern}))


def perturb_continuous_parameters(genome: AlgorithmGenome, *, seed: int, scale: float = 0.05) -> AlgorithmGenome:
    rng = np.random.default_rng(seed)
    parameters = {key: float(value + rng.normal(scale=scale)) for key, value in sorted(genome.continuous_parameters.items())}
    return AlgorithmGenome(genome.n_qubits, list(genome.blocks), parameters, genome.task_family, dict(genome.metadata))


def mutate_genome(genome: AlgorithmGenome, *, seed: int, replacement_pool: Sequence[BlockSpec] = ()) -> AlgorithmGenome:
    rng = np.random.default_rng(seed)
    actions = ["perturb"]
    if genome.blocks: actions.extend(["remove", "replace"] if replacement_pool else ["remove"])
    if replacement_pool: actions.append("add")
    action = actions[int(rng.integers(len(actions)))]
    if action == "perturb": return perturb_continuous_parameters(genome, seed=seed)
    if action == "remove": return remove_block(genome, int(rng.integers(len(genome.blocks))))
    block = replacement_pool[int(rng.integers(len(replacement_pool)))]
    if action == "add": return add_block(genome, block, int(rng.integers(len(genome.blocks) + 1)))
    return replace_block(genome, int(rng.integers(len(genome.blocks))), block)

