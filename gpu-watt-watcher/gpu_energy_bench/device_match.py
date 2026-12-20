"""Resolve a CUDA ordinal to the physical NVML board before metering."""
import os
from uuid import UUID

from . import nvml_utils as nv


def canonical(value):
    if isinstance(value, bytes):
        value = value.decode()
    try:
        return UUID(str(value).removeprefix("GPU-"))
    except ValueError as exc:
        raise RuntimeError("Missing or unsupported GPU UUID (MIG is unsupported)") from exc


def physical_index(cuda_uuid):
    target = canonical(cuda_uuid)
    if nv.pynvml is None:
        raise RuntimeError("Install nvidia-ml-py for GPU metering")
    matches = [i for i in range(nv.device_count())
               if canonical(nv.identify(i)["uuid"]) == target]
    if len(matches) != 1:
        raise RuntimeError("Cannot uniquely match CUDA UUID to an NVML board")
    index = matches[0]
    handle = nv.get_handle(index)
    for query in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
        try:
            processes = getattr(nv.pynvml, query)(handle)
        except (AttributeError, nv.pynvml.NVMLError):
            import warnings
            warnings.warn(f"{query} unavailable. Verify exclusive GPU use independently.")
            continue
        if any(p.pid != os.getpid() for p in processes):
            raise RuntimeError("Shared GPU detected. Use an exclusive board for energy measurements.")
    return index
