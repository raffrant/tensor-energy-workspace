"""Cross-check isolated energy and forced NVML sampling on equal CUDA work."""
import argparse
from dataclasses import asdict
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
import time

from . import nvml_utils as nv
from .device_match import physical_index
from .measurement import measure_execution


def run(seed):
    import torch

    props = torch.cuda.get_device_properties(0)
    board = physical_index(props.uuid)
    torch.manual_seed(seed)
    a, b = [torch.randn((2048, 2048), device="cuda", dtype=torch.float16) for _ in range(2)]
    reference = a.double() @ b.double()
    sync = torch.cuda.synchronize

    def execute():
        for _ in range(80):
            for _ in range(40):
                result = a @ b
            sync()
        return result

    rows = []
    orders = list(permutations(("isolated", "fallback", "shadow")))
    for mode in orders[seed % len(orders)]:
        sampled = mode != "isolated"
        sync()
        start = time.perf_counter()
        while time.perf_counter() - start < 1.5:
            for _ in range(40):
                a @ b
            sync()
        # Disable only the counter reader. All fallback samples come from NVML.
        counters, stamps = [], []

        def reader(index):
            if mode == "fallback":
                return None
            counters.append(nv.total_energy_joules(index))
            return None if sampled else counters[-1]

        def clock():
            stamps.append(time.perf_counter())
            return stamps[-1]

        result = measure_execution(execute, sync, gpu_index=board, isolate_counter=True,
                                   total_energy_reader=reader, sample_interval_s=.05, clock=clock)
        error = float(torch.linalg.norm(result.value.double()-reference)/torch.linalg.norm(reference))
        m = result.measurement
        expected = "power_sample_integration" if sampled else "nvml_total_energy"
        trace = [[result.sampler._t0 + s.t - stamps[0], s.power_w, s.temp_c, s.clock_sm_mhz] for s in result.sampler.samples]
        delta = counters[1]-counters[0] if len(counters) == 2 and None not in counters else None
        rows.append(dict(**asdict(m), mode=mode, counter_delta_j=delta, error=error, expected=expected, trace=trace,
                         passed=m.valid and m.method == expected and m.duration_s >= 1
                         and (mode == "fallback" or (delta is not None and delta > 0))
                         and error <= .001 and (m.sample_count >= 10 if sampled else not trace)))
    return dict(seed=seed, gpu=props.name, uuid=str(props.uuid), driver=nv.driver_version(),
                calls=3200, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--single", type=int)
    args = parser.parse_args()
    if args.single is None:
        args.out.mkdir(parents=True, exist_ok=False)
        for seed in range(200, 206):
            subprocess.run([sys.executable, "-B", "-m", "gpu_energy_bench.verify_meter",
                            str(args.out), "--single", str(seed)], check=True)
    else:
        data = run(args.single)
        with (args.out / f"{args.single}.json").open("x") as f:
            json.dump(data, f, allow_nan=False)
        print(args.single, [(r["method"], r["energy_j"], r["passed"]) for r in data["rows"]], flush=True)

        if not all(row["passed"] for row in data["rows"]):
            sys.exit("meter verification failed, inspect saved measurements")
