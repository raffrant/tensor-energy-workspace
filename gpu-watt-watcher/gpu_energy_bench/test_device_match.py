from types import SimpleNamespace
import pytest
from .device_match import nv, physical_index


def test_remapped_and_shared(monkeypatch):
    ids = ["GPU-" + char * 32 for char in "ab"]
    monkeypatch.setattr(nv, "device_count", lambda: 2)
    monkeypatch.setattr(nv, "identify", lambda i: {"uuid": ids[i]})
    monkeypatch.setattr(nv, "get_handle", lambda i: i)
    processes = []
    monkeypatch.setattr(nv, "pynvml", SimpleNamespace(
        nvmlDeviceGetComputeRunningProcesses=lambda i: processes,
        nvmlDeviceGetGraphicsRunningProcesses=lambda i: []))
    assert physical_index("b"*32) == 1
    with pytest.raises(RuntimeError):
        physical_index("c"*32)
    processes.append(SimpleNamespace(pid=-1))
    with pytest.raises(RuntimeError, match="Shared"):
        physical_index(ids[1])
