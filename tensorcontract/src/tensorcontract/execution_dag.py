"""Serializable execution DAG and correct single-stream interpreter."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .backends.base import ExecutionBackend
from .symbolics.ir import (
    ContractionNode,
    ElementwiseKind,
    ElementwiseNode,
    IndexRole,
    ReductionNode,
    SymbolicGraph,
    SymbolicIndex,
    SymbolicTensor,
    TransposeNode,
)
from .symbolics.planner import SymbolicExecutionPlan


EXECUTION_DAG_SCHEMA = "tensorcontract.execution_dag"
EXECUTION_DAG_SCHEMA_VERSION = 1


class ExecutionDAGError(ValueError):
    """Raised for malformed dependencies or invalid buffer lifetimes."""


class ExecutionOperationKind(str, Enum):
    """Operations represented by the minimal single-stream DAG."""

    ALLOCATE = "allocate"
    CONTRACTION = "contraction"
    TRANSPOSE = "transpose"
    COPY = "copy"
    REDUCTION = "reduction"
    ELEMENTWISE = "elementwise"
    FREE = "free"


@dataclass(frozen=True, slots=True)
class ExecutionIndex:
    """Index information required to reconstruct one-operation graphs."""

    name: str
    dimension: int
    role: IndexRole

    def __post_init__(self) -> None:
        if not self.name or self.dimension < 1:
            raise ExecutionDAGError("execution indices require a name and positive dimension")


@dataclass(frozen=True, slots=True)
class ExecutionDAGNode:
    """One operation/event and its explicit predecessor node IDs."""

    node_id: str
    kind: ExecutionOperationKind
    dependencies: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ExecutionDAGError("execution node ID cannot be empty")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ExecutionDAGError(f"node {self.node_id!r} repeats dependencies")


@dataclass(frozen=True)
class ExecutionDAG:
    """Inspectable backend-neutral operation and lifetime graph."""

    indices: tuple[ExecutionIndex, ...]
    nodes: tuple[ExecutionDAGNode, ...]
    output_names: tuple[str, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (dependency, node.node_id)
            for node in self.nodes
            for dependency in node.dependencies
        )

    def schedule(self) -> tuple[ExecutionDAGNode, ...]:
        """Return a deterministic stable topological order."""
        by_id = {node.node_id: node for node in self.nodes}
        if len(by_id) != len(self.nodes):
            raise ExecutionDAGError("execution DAG node IDs must be unique")
        for node in self.nodes:
            missing = tuple(name for name in node.dependencies if name not in by_id)
            if missing:
                raise ExecutionDAGError(
                    f"node {node.node_id!r} has missing dependencies {missing!r}"
                )
            if node.node_id in node.dependencies:
                raise ExecutionDAGError(f"node {node.node_id!r} depends on itself")
        order = {node.node_id: position for position, node in enumerate(self.nodes)}
        remaining = {node.node_id: set(node.dependencies) for node in self.nodes}
        scheduled: list[ExecutionDAGNode] = []
        completed: set[str] = set()
        while len(scheduled) < len(self.nodes):
            ready = [
                by_id[node_id]
                for node_id, dependencies in remaining.items()
                if node_id not in completed and dependencies <= completed
            ]
            if not ready:
                blocked = sorted(set(by_id) - completed)
                raise ExecutionDAGError(f"execution DAG contains a cycle among {blocked!r}")
            selected = min(ready, key=lambda node: order[node.node_id])
            scheduled.append(selected)
            completed.add(selected.node_id)
        return tuple(scheduled)

    def validate(self) -> None:
        """Validate dependencies, allocations, uses, and free ordering."""
        if len({index.name for index in self.indices}) != len(self.indices):
            raise ExecutionDAGError("execution DAG index names must be unique")
        scheduled = self.schedule()
        ancestors: dict[str, set[str]] = {}
        allocated: dict[str, str] = {}
        producer: dict[str, str] = {}
        uses: dict[str, list[str]] = {}
        freed: set[str] = set()
        for node in scheduled:
            closure = set(node.dependencies)
            for dependency in node.dependencies:
                closure.update(ancestors[dependency])
            ancestors[node.node_id] = closure

            if node.kind is ExecutionOperationKind.ALLOCATE:
                if len(node.outputs) != 1 or node.inputs:
                    raise ExecutionDAGError("allocate nodes require one output and no inputs")
                value = node.outputs[0]
                if value in allocated:
                    raise ExecutionDAGError(f"value {value!r} is allocated more than once")
                allocated[value] = node.node_id
                if bool(node.attributes.get("external_binding", False)):
                    producer[value] = node.node_id
                continue

            if node.kind is ExecutionOperationKind.FREE:
                if len(node.inputs) != 1 or node.outputs:
                    raise ExecutionDAGError("free nodes require one input and no outputs")
                value = node.inputs[0]
                if value not in producer or value in freed:
                    raise ExecutionDAGError(f"free of unavailable value {value!r}")
                if producer[value] not in closure:
                    raise ExecutionDAGError(
                        f"free of {value!r} lacks a dependency edge from its producer"
                    )
                missing_users = [
                    user for user in uses.get(value, ()) if user not in closure
                ]
                if missing_users:
                    raise ExecutionDAGError(
                        f"free of {value!r} does not depend on users {missing_users!r}"
                    )
                freed.add(value)
                continue

            if node.kind not in (
                ExecutionOperationKind.CONTRACTION,
                ExecutionOperationKind.TRANSPOSE,
                ExecutionOperationKind.COPY,
                ExecutionOperationKind.REDUCTION,
                ExecutionOperationKind.ELEMENTWISE,
            ):
                raise ExecutionDAGError(f"unsupported execution node kind {node.kind!r}")
            if len(node.outputs) != 1 or not node.inputs:
                raise ExecutionDAGError(
                    f"compute node {node.node_id!r} requires inputs and one output"
                )
            for value in node.inputs:
                if value not in producer:
                    raise ExecutionDAGError(
                        f"node {node.node_id!r} reads undefined value {value!r}"
                    )
                if value in freed:
                    raise ExecutionDAGError(
                        f"node {node.node_id!r} reads freed value {value!r}"
                    )
                if producer[value] not in closure:
                    raise ExecutionDAGError(
                        f"node {node.node_id!r} lacks a dependency edge from "
                        f"producer of {value!r}"
                    )
                uses.setdefault(value, []).append(node.node_id)
            output = node.outputs[0]
            if output not in allocated:
                raise ExecutionDAGError(
                    f"node {node.node_id!r} writes unallocated value {output!r}"
                )
            if allocated[output] not in closure:
                raise ExecutionDAGError(
                    f"node {node.node_id!r} lacks its allocation dependency"
                )
            if output in producer:
                raise ExecutionDAGError(f"value {output!r} is produced more than once")
            producer[output] = node.node_id

        unavailable = [
            name for name in self.output_names
            if name not in producer or name in freed
        ]
        if unavailable:
            raise ExecutionDAGError(f"DAG outputs are unavailable: {unavailable!r}")

    def report(self) -> str:
        """Return a stable readable operation schedule."""
        lines = [
            f"ExecutionDAG(nodes={len(self.nodes)}, edges={len(self.edges)}, "
            f"outputs={self.output_names})"
        ]
        for position, node in enumerate(self.schedule()):
            lines.append(
                f"  {position:03d} {node.node_id}: {node.kind.value} "
                f"inputs={node.inputs} outputs={node.outputs} "
                f"depends_on={node.dependencies}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_name": EXECUTION_DAG_SCHEMA,
            "schema_version": EXECUTION_DAG_SCHEMA_VERSION,
            "indices": [
                {"name": index.name, "dimension": index.dimension, "role": index.role.value}
                for index in self.indices
            ],
            "nodes": [
                {
                    "node_id": node.node_id,
                    "kind": node.kind.value,
                    "dependencies": list(node.dependencies),
                    "inputs": list(node.inputs),
                    "outputs": list(node.outputs),
                    "attributes": _json_value(node.attributes),
                }
                for node in self.nodes
            ],
            "output_names": list(self.output_names),
            "metadata": _json_value(self.metadata),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def write_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return output

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExecutionDAG":
        if value.get("schema_name") != EXECUTION_DAG_SCHEMA:
            raise ExecutionDAGError("unsupported execution DAG schema")
        if value.get("schema_version") != EXECUTION_DAG_SCHEMA_VERSION:
            raise ExecutionDAGError("unsupported execution DAG schema version")
        dag = cls(
            indices=tuple(
                ExecutionIndex(
                    str(index["name"]),
                    int(index["dimension"]),
                    IndexRole(str(index["role"])),
                )
                for index in value["indices"]
            ),
            nodes=tuple(
                ExecutionDAGNode(
                    node_id=str(node["node_id"]),
                    kind=ExecutionOperationKind(str(node["kind"])),
                    dependencies=tuple(str(item) for item in node["dependencies"]),
                    inputs=tuple(str(item) for item in node["inputs"]),
                    outputs=tuple(str(item) for item in node["outputs"]),
                    attributes=dict(node.get("attributes", {})),
                )
                for node in value["nodes"]
            ),
            output_names=tuple(str(name) for name in value["output_names"]),
            metadata=dict(value.get("metadata", {})),
        )
        dag.validate()
        return dag

    @classmethod
    def from_json(cls, payload: str) -> "ExecutionDAG":
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise ExecutionDAGError("execution DAG JSON must contain an object")
        return cls.from_dict(value)

    @classmethod
    def read_json(cls, path: str | Path) -> "ExecutionDAG":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True, slots=True)
class ExecutionDAGResult:
    """Outputs and deterministic schedule from one single-stream run."""

    outputs: Mapping[str, Any]
    scheduled_node_ids: tuple[str, ...]
    peak_live_values: int

    def output(self, name: str | None = None) -> Any:
        if name is not None:
            return self.outputs[name]
        if len(self.outputs) != 1:
            raise ExecutionDAGError("DAG result has multiple outputs; select one by name")
        return next(iter(self.outputs.values()))


def lower_plan_to_execution_dag(
    compiled_plan: Any,
    *,
    materialize_transposes: bool | None = None,
) -> ExecutionDAG:
    """Lower a symbolic plan or compiled-plan artifact to explicit operations."""
    plan = getattr(compiled_plan, "plan", compiled_plan)
    if not isinstance(plan, SymbolicExecutionPlan):
        raise TypeError("execution DAG lowering requires a SymbolicExecutionPlan")
    plan.validate()
    graph = plan.graph
    nodes: list[ExecutionDAGNode] = []
    producer: dict[str, str] = {}
    last_use: dict[str, int] = {}
    for position, operation in enumerate(graph.operations.values()):
        for dependency in operation.dependencies:
            last_use[dependency] = position

    for name in graph.tensors:
        node_id = f"allocate:{name}"
        nodes.append(ExecutionDAGNode(
            node_id,
            ExecutionOperationKind.ALLOCATE,
            outputs=(name,),
            attributes={
                "external_binding": True,
                "shape": list(graph.value_shape(name)),
                "indices": list(graph.value_indices(name)),
            },
        ))
        producer[name] = node_id

    output_names = graph.output_names
    for position, step in enumerate(plan.steps):
        operation = graph.operations[step.name]
        should_materialize = isinstance(operation, TransposeNode) and (
            bool(operation.metadata.get("materialize", False))
            if materialize_transposes is None
            else materialize_transposes
        )
        if should_materialize:
            temporary = f"__dag_transpose_view_{operation.name}"
            allocate_view = f"allocate:{temporary}"
            nodes.append(ExecutionDAGNode(
                allocate_view,
                ExecutionOperationKind.ALLOCATE,
                dependencies=(producer[operation.input],),
                outputs=(temporary,),
                attributes={"view": True, "shape": list(step.output_shape)},
            ))
            transpose_id = f"transpose:{operation.name}"
            nodes.append(ExecutionDAGNode(
                transpose_id,
                ExecutionOperationKind.TRANSPOSE,
                dependencies=(producer[operation.input], allocate_view),
                inputs=(operation.input,),
                outputs=(temporary,),
                attributes=_operation_attributes(graph, operation),
            ))
            allocate_output = f"allocate:{operation.name}"
            nodes.append(ExecutionDAGNode(
                allocate_output,
                ExecutionOperationKind.ALLOCATE,
                dependencies=(transpose_id,),
                outputs=(operation.name,),
                attributes={"view": False, "shape": list(step.output_shape)},
            ))
            final_compute = f"copy:{operation.name}"
            nodes.append(ExecutionDAGNode(
                final_compute,
                ExecutionOperationKind.COPY,
                dependencies=(transpose_id, allocate_output),
                inputs=(temporary,),
                outputs=(operation.name,),
                attributes={"output_indices": list(operation.output_indices)},
            ))
            nodes.append(ExecutionDAGNode(
                f"free:{temporary}",
                ExecutionOperationKind.FREE,
                dependencies=(final_compute,),
                inputs=(temporary,),
            ))
        else:
            allocate_output = f"allocate:{operation.name}"
            input_producers = tuple(
                dict.fromkeys(producer[name] for name in operation.dependencies)
            )
            nodes.append(ExecutionDAGNode(
                allocate_output,
                ExecutionOperationKind.ALLOCATE,
                dependencies=input_producers,
                outputs=(operation.name,),
                attributes={
                    "view": isinstance(operation, TransposeNode),
                    "shape": list(step.output_shape),
                },
            ))
            kind = _operation_kind(operation)
            final_compute = f"{kind.value}:{operation.name}"
            nodes.append(ExecutionDAGNode(
                final_compute,
                kind,
                dependencies=tuple(dict.fromkeys((*input_producers, allocate_output))),
                inputs=operation.dependencies,
                outputs=(operation.name,),
                attributes=_operation_attributes(graph, operation),
            ))
        producer[operation.name] = final_compute

        for dependency in dict.fromkeys(operation.dependencies):
            if last_use.get(dependency) == position and dependency not in output_names:
                nodes.append(ExecutionDAGNode(
                    f"free:{dependency}",
                    ExecutionOperationKind.FREE,
                    dependencies=(final_compute,),
                    inputs=(dependency,),
                ))

    dag = ExecutionDAG(
        indices=tuple(
            ExecutionIndex(index.name, index.dimension, index.role)
            for index in graph.indices.values()
        ),
        nodes=tuple(nodes),
        output_names=output_names,
        metadata={
            "source": "SymbolicExecutionPlan",
            "strategy": plan.strategy,
            "single_stream": True,
            "allocation_events_are_logical": True,
        },
    )
    dag.validate()
    return dag


def execute_execution_dag(
    dag: ExecutionDAG,
    backend: ExecutionBackend,
    bindings: Mapping[str, Any],
) -> ExecutionDAGResult:
    """Execute the DAG sequentially while enforcing logical lifetimes."""
    dag.validate()
    schedule = dag.schedule()
    values: dict[str, Any] = {}
    allocated: set[str] = set()
    peak_live_values = 0
    for node in schedule:
        if node.kind is ExecutionOperationKind.ALLOCATE:
            name = node.outputs[0]
            allocated.add(name)
            if bool(node.attributes.get("external_binding", False)):
                if name not in bindings:
                    raise ExecutionDAGError(f"missing external binding {name!r}")
                values[name] = bindings[name]
        elif node.kind is ExecutionOperationKind.FREE:
            name = node.inputs[0]
            values.pop(name, None)
            allocated.discard(name)
        elif node.kind is ExecutionOperationKind.COPY:
            values[node.outputs[0]] = execute_dag_compute_node(
                dag, node, backend, values
            )
        else:
            values[node.outputs[0]] = execute_dag_compute_node(
                dag, node, backend, values
            )
        peak_live_values = max(peak_live_values, len(allocated))
    return ExecutionDAGResult(
        {name: values[name] for name in dag.output_names},
        tuple(node.node_id for node in schedule),
        peak_live_values,
    )


def execute_dag_compute_node(
    dag: ExecutionDAG,
    node: ExecutionDAGNode,
    backend: ExecutionBackend,
    values: Mapping[str, Any],
) -> Any:
    """Execute one validated compute/copy node through the existing backend."""
    if node.kind is ExecutionOperationKind.COPY:
        return _copy_value(values[node.inputs[0]])
    if node.kind not in (
        ExecutionOperationKind.CONTRACTION,
        ExecutionOperationKind.TRANSPOSE,
        ExecutionOperationKind.REDUCTION,
        ExecutionOperationKind.ELEMENTWISE,
    ):
        raise ExecutionDAGError(f"node {node.node_id!r} is not executable compute")
    mini_graph = _single_operation_graph(dag.indices, node)
    mini_bindings = {name: values[name] for name in dict.fromkeys(node.inputs)}
    return backend.execute(mini_graph, mini_bindings, node.outputs[0])


def _operation_kind(operation: Any) -> ExecutionOperationKind:
    if isinstance(operation, ContractionNode):
        return ExecutionOperationKind.CONTRACTION
    if isinstance(operation, TransposeNode):
        return ExecutionOperationKind.TRANSPOSE
    if isinstance(operation, ReductionNode):
        return ExecutionOperationKind.REDUCTION
    if isinstance(operation, ElementwiseNode):
        return ExecutionOperationKind.ELEMENTWISE
    raise ExecutionDAGError(f"unsupported plan operation {type(operation).__name__}")


def _operation_attributes(graph: SymbolicGraph, operation: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "input_indices": [
            list(graph.value_indices(name)) for name in operation.dependencies
        ],
        "output_indices": list(operation.output_indices),
    }
    if isinstance(operation, ReductionNode):
        result["reduced_indices"] = list(operation.reduced_indices)
    if isinstance(operation, ElementwiseNode):
        result["elementwise_kind"] = operation.operation.value
    return result


def _single_operation_graph(
    indices: tuple[ExecutionIndex, ...],
    node: ExecutionDAGNode,
) -> SymbolicGraph:
    graph = SymbolicGraph()
    for index in indices:
        graph.add_index(SymbolicIndex(index.name, index.dimension, index.role))
    input_indices = tuple(
        tuple(str(index) for index in signature)
        for signature in node.attributes["input_indices"]
    )
    for name, signature in dict(zip(node.inputs, input_indices)).items():
        graph.add_tensor(SymbolicTensor(
            name,
            signature,
            tuple(graph.indices[index].dimension for index in signature),
        ))
    output = node.outputs[0]
    output_indices = tuple(str(index) for index in node.attributes["output_indices"])
    if node.kind is ExecutionOperationKind.CONTRACTION:
        operation = ContractionNode(output, node.inputs, output_indices)
    elif node.kind is ExecutionOperationKind.TRANSPOSE:
        operation = TransposeNode(output, node.inputs[0], output_indices)
    elif node.kind is ExecutionOperationKind.REDUCTION:
        operation = ReductionNode(
            output,
            node.inputs[0],
            tuple(str(index) for index in node.attributes["reduced_indices"]),
            output_indices,
        )
    elif node.kind is ExecutionOperationKind.ELEMENTWISE:
        operation = ElementwiseNode(
            output,
            node.inputs,
            output_indices,
            ElementwiseKind(str(node.attributes["elementwise_kind"])),
        )
    else:
        raise ExecutionDAGError(f"cannot build graph for {node.kind.value!r}")
    graph.add_operation(operation)
    return graph


def _copy_value(value: Any) -> Any:
    clone = getattr(value, "clone", None)
    if callable(clone):
        return clone()
    return np.asarray(value).copy()


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    raise ExecutionDAGError(
        f"execution DAG metadata contains unsupported {type(value).__name__}"
    )


__all__ = [
    "EXECUTION_DAG_SCHEMA",
    "EXECUTION_DAG_SCHEMA_VERSION",
    "ExecutionDAG",
    "ExecutionDAGError",
    "ExecutionDAGNode",
    "ExecutionDAGResult",
    "ExecutionIndex",
    "ExecutionOperationKind",
    "execute_execution_dag",
    "execute_dag_compute_node",
    "lower_plan_to_execution_dag",
]
