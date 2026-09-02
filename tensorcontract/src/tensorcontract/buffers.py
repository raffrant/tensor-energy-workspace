"""Minimal backend-neutral reusable buffer pool."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any


class BufferPoolError(RuntimeError):
    """Raised when a buffer lifecycle or backend allocation is invalid."""


@dataclass(frozen=True, slots=True)
class BufferSpec:
    """Exact compatibility requirements for one logical output buffer."""

    shape: tuple[int, ...]
    dtype: str
    device: str
    layout: str
    itemsize_bytes: int

    def __post_init__(self) -> None:
        if any(dimension < 0 for dimension in self.shape):
            raise BufferPoolError("buffer dimensions must be nonnegative")
        if not self.dtype or not self.device or not self.layout:
            raise BufferPoolError("buffer dtype, device, and layout are required")
        if self.itemsize_bytes < 1:
            raise BufferPoolError("buffer itemsize must be positive")

    @property
    def nbytes(self) -> int:
        return prod(self.shape) * self.itemsize_bytes


@dataclass(frozen=True, slots=True)
class BufferPoolStatistics:
    acquisitions: int
    allocations: int
    reuses: int
    releases: int
    allocation_failures: int
    live_buffers: int
    free_buffers: int
    peak_live_buffers: int
    allocated_bytes: int
    reused_bytes: int
    peak_live_bytes: int

    @property
    def allocations_avoided(self) -> int:
        return self.reuses


@dataclass(frozen=True, slots=True)
class PooledExecution:
    """A numerical result and an immutable snapshot of pool statistics."""

    value: Any
    statistics: BufferPoolStatistics


@dataclass(frozen=True, slots=True)
class _BufferEntry:
    buffer_id: int
    value: Any
    spec: BufferSpec


class ReusableBufferPool:
    """Reuse only released buffers with exactly matching requirements."""

    def __init__(self) -> None:
        self._active: dict[str, _BufferEntry] = {}
        self._free: dict[BufferSpec, list[_BufferEntry]] = {}
        self._next_buffer_id = 0
        self._acquisitions = 0
        self._allocations = 0
        self._reuses = 0
        self._releases = 0
        self._allocation_failures = 0
        self._peak_live_buffers = 0
        self._allocated_bytes = 0
        self._reused_bytes = 0
        self._peak_live_bytes = 0

    def acquire(
        self,
        name: str,
        spec: BufferSpec,
        allocator: Callable[[BufferSpec], Any],
        validator: Callable[[Any, BufferSpec], bool] | None = None,
    ) -> Any:
        """Acquire one active buffer, allocating only when reuse is impossible."""
        if not name or name in self._active:
            raise BufferPoolError(f"buffer name {name!r} is empty or already active")
        self._acquisitions += 1
        free = self._free.get(spec)
        if free:
            entry = free.pop(0)
            self._reuses += 1
            self._reused_bytes += spec.nbytes
        else:
            try:
                value = allocator(spec)
                if validator is not None and not validator(value, spec):
                    raise BufferPoolError(
                        f"allocator returned a buffer incompatible with {spec}"
                    )
            except Exception:
                self._allocation_failures += 1
                raise
            entry = _BufferEntry(self._next_buffer_id, value, spec)
            self._next_buffer_id += 1
            self._allocations += 1
            self._allocated_bytes += spec.nbytes
        self._active[name] = entry
        live_bytes = sum(item.spec.nbytes for item in self._active.values())
        self._peak_live_buffers = max(self._peak_live_buffers, len(self._active))
        self._peak_live_bytes = max(self._peak_live_bytes, live_bytes)
        return entry.value

    def release(self, name: str) -> None:
        """Release an active logical name after its last use."""
        try:
            entry = self._active.pop(name)
        except KeyError as error:
            raise BufferPoolError(f"buffer {name!r} is not active") from error
        self._free.setdefault(entry.spec, []).append(entry)
        self._releases += 1

    def owns(self, name: str) -> bool:
        return name in self._active

    def statistics(self) -> BufferPoolStatistics:
        return BufferPoolStatistics(
            acquisitions=self._acquisitions,
            allocations=self._allocations,
            reuses=self._reuses,
            releases=self._releases,
            allocation_failures=self._allocation_failures,
            live_buffers=len(self._active),
            free_buffers=sum(len(items) for items in self._free.values()),
            peak_live_buffers=self._peak_live_buffers,
            allocated_bytes=self._allocated_bytes,
            reused_bytes=self._reused_bytes,
            peak_live_bytes=self._peak_live_bytes,
        )


__all__ = [
    "BufferPoolError",
    "BufferPoolStatistics",
    "BufferSpec",
    "PooledExecution",
    "ReusableBufferPool",
]
