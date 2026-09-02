"""Information-theoretic metrics for benchmark outputs.

These are software observability metrics, not thermodynamic entropy.  They are
useful for detecting degenerate workloads (for example, an optimiser replacing
real work with an all-zero result) and for comparing switching activity.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any


def byte_entropy(data: bytes) -> float:
    """Shannon entropy of the byte distribution, in bits/byte (0..8)."""
    if not data:
        return 0.0
    counts = Counter(data)
    n = len(data)
    return -sum((count / n) * math.log2(count / n) for count in counts.values())


def bit_density(data: bytes) -> float:
    """Fraction of bits set to one."""
    if not data:
        return 0.0
    return sum(value.bit_count() for value in data) / (8.0 * len(data))


def bit_transition_rate(data: bytes) -> float:
    """Fraction of adjacent bits that change in the serialized byte stream."""
    if len(data) < 2:
        return 0.0
    transitions = 0
    comparisons = 0
    previous = data[0]
    for current in data[1:]:
        transitions += (previous ^ current).bit_count()
        comparisons += 8
        previous = current
    return transitions / comparisons


def tensor_information(tensor: Any, max_bytes: int = 1_048_576) -> dict[str, float | int]:
    """Copy a bounded tensor sample to CPU and describe its byte representation."""
    raw = tensor.detach().contiguous().view(-1).cpu().numpy().tobytes()[:max_bytes]
    return {
        "output_sample_bytes": len(raw),
        "output_byte_entropy_bits": byte_entropy(raw),
        "output_bit_density": bit_density(raw),
        "output_bit_transition_rate": bit_transition_rate(raw),
    }
