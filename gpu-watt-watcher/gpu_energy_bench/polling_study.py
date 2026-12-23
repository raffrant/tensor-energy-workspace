"""Measure sensitivity to telemetry traffic on fixed resident matrix products."""
import argparse
import json
from pathlib import Path
import time
from statistics import median

from . import nvml_utils as nv
from .device_match import physical_index
from .telemetry import TelemetrySampler

MODES = ("isolated", "power50", "snapshot50", "snapshot200")


def orders():
    # Balance position and the immediately preceding method across blocks.
    for i in range(4):
        yield [MODES[(i+j) % 4] for j in (0, 1, 3, 2)]


def run(out, gpu):
    import torch

    torch.cuda.set_device(gpu)
    props = torch.cuda.get_device_properties(gpu)
    board = physical_index(props.uuid)
    if nv.total_energy_joules(board) is None:
        raise RuntimeError("comparison requires cumulative energy support")
    data = dict(schema="polling-study-v1", gpu_uuid=str(props.uuid), name=props.name,
                driver=nv.driver_version(), runtime=torch.version.cuda, calls=3200,
                scope="gpu_board", rows=[], complete=False)
    out.mkdir(parents=True, exist_ok=False)

    def save():
        tmp = out / "partial.json"
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(out / "study.json")

    for block, order in enumerate(orders()):
        gen = torch.Generator(device=f"cuda:{gpu}").manual_seed(500+block)
        a, b = [torch.randn((2048, 2048), generator=gen, device=gpu, dtype=torch.float16)
                for _ in range(2)]
        reference = a.double() @ b.double()

        def chunk():
            for _ in range(40):
                result = a @ b
            torch.cuda.synchronize(gpu)
            return result

        for mode in order:
            physical_index(props.uuid)
            meter = TelemetrySampler(board, .2 if mode == "snapshot200" else .05,
                                     power_only=mode == "power50")
            torch.cuda.synchronize(gpu)
            warm = time.perf_counter()
            while time.perf_counter()-warm < 1.5:
                chunk()
            if mode != "isolated":
                meter.start()
            try:
                before = nv.total_energy_joules(board)
                start_ns = time.time_ns()
                start = time.perf_counter()
                for _ in range(data["calls"] // 40):
                    value = chunk()
                end = time.perf_counter()
                end_ns = time.time_ns()
                after = nv.total_energy_joules(board)
            finally:
                if mode != "isolated":
                    meter.stop()
            error = float(torch.linalg.norm(value.double()-reference)/torch.linalg.norm(reference))
            if before is None or after is None or not after > before or not error <= .001:
                raise RuntimeError("invalid counter delta or output")
            power_j, count = meter.power_window(start, end)
            trace = [[meter._t0+s.t-start, s.power_w] for s in meter.samples]
            row = dict(block=block, mode=mode, start_ns=start_ns, end_ns=end_ns, seconds=end-start,
                       counter_j=after-before, sampled_j=power_j, samples=count, trace=trace, error=error)
            data["rows"].append(row)
            save()
            print(block, mode, round(after-before, 2), power_j, count, flush=True)
    data["complete"] = True
    save()


def summarize(data):
    rows = data["rows"]
    if not data["complete"] or [(r["block"], r["mode"]) for r in rows] != [
            (i, m) for i, order in enumerate(orders()) for m in order]:
        raise ValueError("incomplete or unbalanced study")
    result = {}
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        valid = [r for r in group if r["sampled_j"] is not None]
        result[mode] = dict(counter_j=median(r["counter_j"] for r in group),
                            seconds=median(r["seconds"] for r in group),
                            sampled_j=median(r["sampled_j"] for r in valid) if valid else None,
                            integrated_windows=len(valid))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        run(args.out, args.gpu)
    print(json.dumps(summarize(json.loads((args.out / "study.json").read_text())), indent=2))
