"""Reference NumPy executor for explicit pairwise plans."""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .ir import TensorNetwork

if TYPE_CHECKING:
    from .planner import ContractionPlan


def _einsum_pair(a: NDArray, ai: tuple[str, ...], b: NDArray, bi: tuple[str, ...], out: tuple[str, ...]) -> NDArray:
    labels = {name: n for n, name in enumerate(dict.fromkeys(ai + bi + out))}
    return np.einsum(a, [labels[x] for x in ai], b, [labels[x] for x in bi], [labels[x] for x in out], optimize=False)


def _execute_numpy_once(
    network: TensorNetwork,
    plan: "ContractionPlan",
    coordinates: dict[str, int] | None = None,
) -> NDArray:
    values: dict[str, NDArray] = {}
    selected = coordinates or {}
    for name, node in network.nodes.items():
        value = np.asarray(node.data)
        for index, coordinate in selected.items():
            if index in node.indices:
                value = np.take(value, [coordinate], axis=node.indices.index(index))
        values[name] = value
    indices = {name: node.indices for name, node in network.nodes.items()}
    for step in plan.steps:
        values[step.output] = _einsum_pair(values.pop(step.left), indices.pop(step.left), values.pop(step.right), indices.pop(step.right), step.output_indices)
        indices[step.output] = step.output_indices
    if not values:
        result = np.asarray(1.0)
    elif len(values) == 1:
        name, result = next(iter(values.items()))
        current = indices[name]
        if current != network.open_indices:
            labels = {x: i for i, x in enumerate(dict.fromkeys(current + network.open_indices))}
            result = np.einsum(result, [labels[x] for x in current], [labels[x] for x in network.open_indices])
    else:
        raise ValueError("plan did not contract all tensors")
    return np.asarray(result * network.scalar)


def execute_numpy(network: TensorNetwork, plan: "ContractionPlan") -> NDArray:
    """Execute an ordinary or exact closed-index-sliced contraction plan."""
    if not plan.slicing_indices:
        return _execute_numpy_once(network, plan)
    expected_dimensions = tuple(
        (index, network.indices[index].dimension) for index in plan.slicing_indices
    )
    if expected_dimensions != plan.slicing_dimensions:
        raise ValueError(
            "sliced plan dimensions do not match the supplied tensor network"
        )
    if any(index in network.open_indices for index in plan.slicing_indices):
        raise ValueError("exact sum slicing is only supported for closed indices")

    accumulated: NDArray | None = None
    dimensions = tuple(dimension for _, dimension in plan.slicing_dimensions)
    for values in product(*(range(dimension) for dimension in dimensions)):
        coordinates = dict(zip(plan.slicing_indices, values))
        result = _execute_numpy_once(network, plan, coordinates)
        if accumulated is None:
            accumulated = result.copy()
        else:
            np.add(accumulated, result, out=accumulated)
    if accumulated is None:  # pragma: no cover - index dimensions are positive
        raise ValueError("sliced execution produced no coordinate slices")
    return accumulated


def contract_numpy(network: TensorNetwork) -> NDArray:
    from .planner import PlanConstraints, plan_contraction
    return execute_numpy(network, plan_contraction(network, PlanConstraints()).selected)


def execute_torch(network: TensorNetwork, plan: "ContractionPlan", bindings=None):
    """Execute an ordinary pairwise plan with prepared PyTorch tensors.

    PyTorch remains optional: importing TensorContract does not import or
    require it. This narrow executor exists for calibrated CUDA plan runs.
    """
    try:
        import torch
    except (ImportError, OSError) as error:  # pragma: no cover - optional dependency
        raise RuntimeError("PyTorch is required for execute_torch") from error
    if plan.slicing_indices:
        raise ValueError("execute_torch calibration does not support sliced plans")
    supplied = bindings or {
        name: torch.as_tensor(node.data) for name, node in network.nodes.items()
    }
    if set(supplied) != set(network.nodes):
        raise ValueError("bindings must cover exactly the tensor network nodes")
    values = dict(supplied)
    indices = {name: node.indices for name, node in network.nodes.items()}
    for step in plan.steps:
        left = values.pop(step.left)
        right = values.pop(step.right)
        left_indices = indices.pop(step.left)
        right_indices = indices.pop(step.right)
        labels = {
            name: number
            for number, name in enumerate(dict.fromkeys(
                left_indices + right_indices + step.output_indices
            ))
        }
        values[step.output] = torch.einsum(
            left, [labels[item] for item in left_indices],
            right, [labels[item] for item in right_indices],
            [labels[item] for item in step.output_indices],
        )
        indices[step.output] = step.output_indices
    if len(values) != 1:
        raise ValueError("plan did not contract all tensors")
    name, result = next(iter(values.items()))
    current = indices[name]
    if current != network.open_indices:
        labels = {item: number for number, item in enumerate(dict.fromkeys(current + network.open_indices))}
        result = torch.einsum(
            result, [labels[item] for item in current],
            [labels[item] for item in network.open_indices],
        )
    return result * network.scalar
