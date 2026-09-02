"""Best-effort GPU hardware and software inventory."""
from __future__ import annotations

import platform
import subprocess
from typing import Any

from . import nvml_utils as nv


def _nvidia_smi_query(index: int) -> dict[str, Any]:
    fields = [
        "name", "uuid", "pci.bus_id", "driver_version", "vbios_version",
        "memory.total", "power.default_limit", "power.min_limit",
        "power.max_limit", "clocks.max.sm", "clocks.max.memory",
    ]
    cmd = [
        "nvidia-smi", "-i", str(index),
        f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        return {"nvidia_smi_error": str(exc)}
    if proc.returncode:
        return {"nvidia_smi_error": (proc.stderr or proc.stdout).strip()}
    values = [value.strip() for value in proc.stdout.splitlines()[0].split(",")]
    return dict(zip(fields, values))


def inventory(index: int = 0) -> dict[str, Any]:
    result: dict[str, Any] = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu_index": index,
    }
    result.update(_nvidia_smi_query(index))
    try:
        result.update(nv.identify(index))
        result["driver_version"] = nv.driver_version()
        result["cuda_driver_version"] = nv.cuda_driver_version()
    except Exception as exc:
        result["nvml_error"] = str(exc)
    try:
        import torch
        result.update({
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
        })
    except Exception as exc:
        result["torch_error"] = str(exc)
    return result
