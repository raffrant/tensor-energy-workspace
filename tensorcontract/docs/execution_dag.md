# Execution DAG

Stage 13 lowers the existing `SymbolicExecutionPlan` into an explicit,
backend-neutral operation graph without replacing the planner or eager
backends. The implementation is in
`src/tensorcontract/execution_dag.py`.

## Operations and dependencies

`ExecutionOperationKind` represents:

- contraction;
- transpose;
- copy;
- reduction;
- elementwise operations already supported by the symbolic runtime;
- logical allocation events;
- logical free events.

Every `ExecutionDAGNode` has a stable ID, input/output value names, explicit
predecessor node IDs, and small JSON-compatible attributes. `ExecutionDAG.edges`
exposes dependency pairs and `ExecutionDAG.report()` prints the deterministic
schedule.

Allocation/free nodes describe logical value lifetime. They do not claim that
NumPy or PyTorch performed a physical allocator call at exactly that point.
The existing backend remains responsible for physical storage.

## Lowering

```python
from tensorcontract.execution_dag import lower_plan_to_execution_dag

dag = lower_plan_to_execution_dag(compiled_plan)
print(dag.report())
dag.write_json("execution-dag.json")
```

Both a `SymbolicExecutionPlan` and the Stage 05 `CompiledPlanArtifact` wrapper
are accepted. Lowering:

1. creates external allocation events for input bindings;
2. creates an allocation and compute node for each planned operation;
3. derives producer/consumer dependencies from the lowered symbolic graph;
4. emits free events immediately after the original value's last consumer;
5. retains graph outputs;
6. lowers a transpose marked with `metadata={"materialize": True}` into a
   transpose view followed by an explicit copy.

The `materialize_transposes` argument can force or disable that copy behavior
for all transpose nodes.

## Validation and serialization

The versioned JSON schema records indices, operation nodes, dependencies,
outputs, and metadata. Loading or executing validates:

- unique node and index IDs;
- existing dependency targets;
- acyclicity;
- producer and allocation dependencies before every read/write;
- no use after free;
- free events ordered after the producer and every known consumer;
- retained outputs remaining live.

Serialization is stable for JSON-compatible metadata:

```python
payload = dag.to_json()
restored = ExecutionDAG.from_json(payload)
assert restored.to_json() == payload
```

## Single-stream execution

```python
from tensorcontract.backends import NumPyBackend
from tensorcontract.execution_dag import execute_execution_dag

execution = execute_execution_dag(dag, NumPyBackend(), bindings)
result = execution.output()
```

The scheduler uses a stable topological order and executes one node at a time.
For contraction, transpose, reduction, and elementwise nodes it reconstructs a
one-operation symbolic graph and calls the existing backend. Copies use
`Tensor.clone()` when present or a NumPy copy otherwise. This preserves current
backend numerical behavior rather than introducing new kernels.

## Limitations

- Scheduling is synchronous and single-stream only.
- Allocation events are logical; Stage 13 does not add a new physical buffer
  allocator or connect the Stage 08 pool to every backend.
- Copies are introduced only for explicitly materialized transposes. There is
  no copy-elimination or placement pass.
- The DAG does not yet contain streams, events, host/device transfers, kernel
  candidates, or asynchronous overlap.
- Lowering currently supports the symbolic execution-plan representation, not
  the older concrete `ContractionPlan`.

