"""Parse Nsight Compute CSV output into stable, machine-readable counters."""
from __future__ import annotations

import csv
import io
from typing import Any


def _number(value: str) -> float | str | None:
    clean = value.strip().replace(",", "")
    if clean in {"", "N/A", "n/a"}:
        return None
    try:
        return float(clean)
    except ValueError:
        return value.strip()


def parse_ncu_csv(text: str) -> list[dict[str, Any]]:
    """Parse either raw-page or details-page `ncu --csv` output."""
    lines = [
        line for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(("==", "Invocations"))
    ]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    header_index = next(
        (
            i for i, row in enumerate(rows)
            if any(cell.strip() in {"Kernel Name", "Metric Name"} for cell in row)
        ),
        None,
    )
    if header_index is None:
        return []
    header = [cell.strip() for cell in rows[header_index]]
    parsed = []
    for row in rows[header_index + 1:]:
        if len(row) != len(header):
            continue
        item = {key: _number(value) for key, value in zip(header, row)}
        if any(value is not None for value in item.values()):
            parsed.append(item)
    return parsed


def summarize_counters(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Index raw metrics by kernel and metric name when those columns exist."""
    summary: dict[str, dict[str, Any]] = {}
    for row in rows:
        kernel = str(row.get("Kernel Name") or row.get("Kernel") or "unknown")
        metric = row.get("Metric Name")
        if metric:
            summary.setdefault(kernel, {})[str(metric)] = {
                "value": row.get("Metric Value"),
                "unit": row.get("Metric Unit"),
            }
    return {"rows": len(rows), "kernels": summary}
