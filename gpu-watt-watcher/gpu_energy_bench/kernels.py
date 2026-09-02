"""Kernel registry — tiny pluggable interface.

A kernel is any function with this signature:

    run_kernel(device: str, **params) -> KernelResult

It must do its own warmup + torch.cuda.synchronize() around the timed region.
Adding a new kernel is just: write the function, then `register("name", fn)`.

Each kernel reports the *useful work* it produced through `work_amount` and
`work_unit`. For microbenchmarks the natural unit is "gflops"; for AI training
workloads it's "samples" or "tokens"; for inference it's "tokens" or "requests".
The runner uses (energy_j / work_amount) to compute the headline
"energy per unit of useful work" metric.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import time


@dataclass
class KernelResult:
    elapsed_s: float
    flops: float                     # total FLOPs across all reps (0 if unknown)
    repetitions: int = 1
    checksum: Optional[float] = None
    # ---- useful-work accounting (new) -----------------------------------
    work_amount: float = 0.0         # e.g. tokens processed, samples seen
    work_unit: str = "gflops"        # "gflops" | "tokens" | "samples" | "requests"
    workload_type: str = "microbenchmark"  # "training" | "inference" | "microbenchmark"
    # ---- optional latency stats (inference) -----------------------------
    latency_mean_ms: Optional[float] = None
    latency_p95_ms: Optional[float] = None
    extra: dict[str, Any] = field(default_factory=dict)
    output_sample: Any = field(default=None, repr=False)

    def __post_init__(self):
        # Default work_amount for microbenchmarks = total GFLOPs.
        if self.work_amount == 0.0 and self.work_unit == "gflops":
            self.work_amount = self.flops / 1e9

    @property
    def gflops_per_s(self) -> float:
        return (self.flops / 1e9) / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def throughput_per_s(self) -> float:
        return self.work_amount / self.elapsed_s if self.elapsed_s > 0 else 0.0


KernelFn = Callable[..., KernelResult]
MeasureFn = Callable[[Callable[[], Any], Callable[[], None]], tuple[Any, float]]
_REGISTRY: dict[str, KernelFn] = {}


def register(name: str, fn: KernelFn) -> None:
    _REGISTRY[name] = fn


def get(name: str) -> KernelFn:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown kernel '{name}'. Available: {list(_REGISTRY)}")
    return _REGISTRY[name]


def list_kernels() -> list[str]:
    return sorted(_REGISTRY)


def _torch_dtype(name: str):
    import torch
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _sync(dev) -> None:
    import torch
    if dev.type == "cuda":
        torch.cuda.synchronize()


def _execute_region(operation: Callable[[], Any], dev, measure: Optional[MeasureFn]):
    """Execute only steady-state work inside the optional energy boundary."""
    if measure is not None:
        return measure(operation, lambda: _sync(dev))
    _sync(dev)
    t0 = time.perf_counter()
    value = operation()
    _sync(dev)
    return value, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Built-in kernels
# ---------------------------------------------------------------------------

def _matmul(device: str, size: int = 4096, repetitions: int = 10,
            dtype: str = "float32", warmup: int = 2,
            _measure: Optional[MeasureFn] = None) -> KernelResult:
    """Square matmul A @ B, repeated. FLOPs per matmul = 2 * N^3."""
    import torch

    dev = torch.device(device)
    torch_dtype = _torch_dtype(dtype)
    a = torch.randn((size, size), device=dev, dtype=torch_dtype)
    b = torch.randn((size, size), device=dev, dtype=torch_dtype)

    # First launch/materialization is the compilation/lazy-initialization phase.
    c = a @ b
    for _ in range(max(0, warmup - 1)):
        c = a @ b
    _sync(dev)

    def execute():
        result = None
        for _ in range(repetitions):
            result = a @ b
        return result
    c, elapsed = _execute_region(execute, dev, _measure)

    flops = 2.0 * (size ** 3) * repetitions
    checksum = float(c.float().sum().item())

    return KernelResult(
        elapsed_s=elapsed, flops=flops, repetitions=repetitions,
        checksum=checksum, work_unit="gflops",
        workload_type="microbenchmark",
        extra={"size": size, "dtype": dtype},
        output_sample=c,
    )


register("matmul", _matmul)


# ---------------------------------------------------------------------------
# Memory and data-movement microbenchmarks
# ---------------------------------------------------------------------------

def _memory_copy(device: str, size_mb: int = 512, repetitions: int = 50,
                 dtype: str = "float32", warmup: int = 5,
                 _measure: Optional[MeasureFn] = None) -> KernelResult:
    """Device-to-device streaming copy. Two bytes of traffic per copied byte."""
    import torch

    dev = torch.device(device)
    torch_dtype = _torch_dtype(dtype)
    element_size = torch.empty((), dtype=torch_dtype).element_size()
    elements = max(1, size_mb * 1024**2 // element_size)
    source = torch.randn(elements, device=dev, dtype=torch_dtype)
    destination = torch.empty_like(source)
    destination.copy_(source)  # compile/lazy initialization
    for _ in range(max(0, warmup - 1)):
        destination.copy_(source)
    _sync(dev)
    def execute():
        for _ in range(repetitions):
            destination.copy_(source)
        return destination
    _, elapsed = _execute_region(execute, dev, _measure)
    bytes_moved = float(2 * elements * element_size * repetitions)
    gb_moved = bytes_moved / 1e9
    return KernelResult(
        elapsed_s=elapsed, flops=0.0, repetitions=repetitions,
        checksum=float(destination[:1024].float().sum().item()),
        work_amount=gb_moved, work_unit="GB", workload_type="memory",
        extra={
            "dtype": dtype, "size_mb": size_mb, "bytes_moved": bytes_moved,
            "bandwidth_gbps": gb_moved / elapsed if elapsed else 0.0,
            "arithmetic_intensity_flop_per_byte": 0.0,
            "access_pattern": "contiguous",
        },
        output_sample=destination,
    )


register("memory_copy", _memory_copy)


def _strided_read(device: str, size_mb: int = 512, stride: int = 16,
                  repetitions: int = 50, dtype: str = "float32",
                  warmup: int = 5, _measure: Optional[MeasureFn] = None) -> KernelResult:
    """Read a strided view into contiguous storage to expose coalescing costs."""
    import torch

    dev = torch.device(device)
    torch_dtype = _torch_dtype(dtype)
    element_size = torch.empty((), dtype=torch_dtype).element_size()
    elements = max(stride, size_mb * 1024**2 // element_size)
    source = torch.randn(elements, device=dev, dtype=torch_dtype)
    view = source[::stride]
    destination = torch.empty_like(view)
    destination.copy_(view)  # compile/lazy initialization
    for _ in range(max(0, warmup - 1)):
        destination.copy_(view)
    _sync(dev)
    def execute():
        for _ in range(repetitions):
            destination.copy_(view)
        return destination
    _, elapsed = _execute_region(execute, dev, _measure)
    # Useful traffic counts requested elements, not cache-line overfetch.
    useful_bytes = float(2 * view.numel() * element_size * repetitions)
    useful_gb = useful_bytes / 1e9
    return KernelResult(
        elapsed_s=elapsed, flops=0.0, repetitions=repetitions,
        checksum=float(destination[:1024].float().sum().item()),
        work_amount=useful_gb, work_unit="useful_GB", workload_type="memory",
        extra={
            "dtype": dtype, "size_mb": size_mb, "stride": stride,
            "useful_bytes_moved": useful_bytes,
            "bandwidth_gbps": useful_gb / elapsed if elapsed else 0.0,
            "arithmetic_intensity_flop_per_byte": 0.0,
            "access_pattern": f"stride_{stride}",
        },
        output_sample=destination,
    )


register("strided_read", _strided_read)


def _addcmul(device: str, size_mb: int = 512, repetitions: int = 50,
             dtype: str = "float32", fused: bool = True,
             warmup: int = 5, _measure: Optional[MeasureFn] = None) -> KernelResult:
    """Compare one fused pointwise kernel with an equivalent two-kernel chain."""
    import torch

    dev = torch.device(device)
    torch_dtype = _torch_dtype(dtype)
    element_size = torch.empty((), dtype=torch_dtype).element_size()
    elements = max(1, size_mb * 1024**2 // element_size)
    base = torch.randn(elements, device=dev, dtype=torch_dtype)
    left = torch.randn_like(base)
    right = torch.randn_like(base)
    output = torch.empty_like(base)
    temporary = torch.empty_like(base)

    def operation():
        if fused:
            torch.addcmul(base, left, right, out=output)
        else:
            torch.mul(left, right, out=temporary)
            torch.add(base, temporary, out=output)

    operation()  # compile/lazy initialization
    for _ in range(max(0, warmup - 1)):
        operation()
    _sync(dev)
    def execute():
        for _ in range(repetitions):
            operation()
        return output
    _, elapsed = _execute_region(execute, dev, _measure)
    flops = float(2 * elements * repetitions)
    # Minimum algorithmic traffic: fused=3 reads+1 write; unfused adds temp R/W.
    tensors_moved = 4 if fused else 6
    bytes_moved = float(tensors_moved * elements * element_size * repetitions)
    gb_moved = bytes_moved / 1e9
    return KernelResult(
        elapsed_s=elapsed, flops=flops, repetitions=repetitions,
        checksum=float(output[:1024].float().sum().item()),
        work_amount=gb_moved, work_unit="GB", workload_type="data_movement",
        extra={
            "dtype": dtype, "size_mb": size_mb, "fused": fused,
            "kernel_launches_per_repetition": 1 if fused else 2,
            "minimum_bytes_moved": bytes_moved,
            "bandwidth_gbps": gb_moved / elapsed if elapsed else 0.0,
            "arithmetic_intensity_flop_per_byte": flops / bytes_moved,
        },
        output_sample=output,
    )


register("addcmul", _addcmul)


def _waveform_alu(device: str, vcd_path: str, size_mb: int = 512,
                  trace_repetitions: int = 100, warmup: int = 5,
                  _measure: Optional[MeasureFn] = None) -> KernelResult:
    """Replay the operation sequence from simplestart's ALU VCD on tensors."""
    import torch
    from .vcd_metrics import alu_operation_trace

    operations = alu_operation_trace(vcd_path)
    if not operations:
        raise ValueError(f"No binary 'op' values found in VCD: {vcd_path}")
    dev = torch.device(device)
    # uint8 matches alu.sv's 8-bit wraparound and bitwise semantics.
    elements = max(1, size_mb * 1024**2)
    a = torch.randint(0, 256, (elements,), device=dev, dtype=torch.uint8)
    b = torch.randint(0, 256, (elements,), device=dev, dtype=torch.uint8)
    output = torch.empty_like(a)

    def replay():
        for event in operations:
            code = event["code"]
            if code == 0:
                torch.add(a, b, out=output)
            elif code == 1:
                torch.sub(a, b, out=output)
            elif code == 2:
                torch.bitwise_and(a, b, out=output)
            else:
                torch.bitwise_xor(a, b, out=output)

    replay()  # compile/lazy initialization
    for _ in range(max(0, warmup - 1)):
        replay()
    _sync(dev)
    def execute():
        for _ in range(trace_repetitions):
            replay()
        return output
    _, elapsed = _execute_region(execute, dev, _measure)
    operation_count = len(operations) * trace_repetitions
    bytes_moved = float(3 * elements * operation_count)  # a+b read, y write
    gb_moved = bytes_moved / 1e9
    integer_ops = float(elements * operation_count)
    return KernelResult(
        elapsed_s=elapsed, flops=0.0, repetitions=trace_repetitions,
        checksum=float(output[:1024].sum().item()),
        work_amount=gb_moved, work_unit="GB", workload_type="rtl_trace_replay",
        extra={
            "vcd_path": str(vcd_path), "size_mb": size_mb,
            "trace_repetitions": trace_repetitions,
            "trace_operations": operations,
            "gpu_kernel_launches": operation_count,
            "integer_operations": integer_ops,
            "minimum_bytes_moved": bytes_moved,
            "bandwidth_gbps": gb_moved / elapsed if elapsed else 0.0,
            "integer_gops": integer_ops / elapsed / 1e9 if elapsed else 0.0,
            "arithmetic_intensity_integer_op_per_byte": integer_ops / bytes_moved,
        },
        output_sample=output,
    )


register("waveform_alu", _waveform_alu)


# ---------------------------------------------------------------------------
# Training-like microbenchmark — a small Transformer encoder block
# ---------------------------------------------------------------------------

def _train_transformer(device: str, batch_size: int = 16, seq_len: int = 256,
                       d_model: int = 512, n_heads: int = 8, n_layers: int = 2,
                       steps: int = 20, dtype: str = "float32",
                       warmup: int = 2, _measure: Optional[MeasureFn] = None) -> KernelResult:
    """Forward+backward of a small Transformer encoder. Work unit = tokens."""
    import torch
    from torch import nn

    dev = torch.device(device)
    torch_dtype = _torch_dtype(dtype)

    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=n_heads,
        dim_feedforward=4 * d_model, batch_first=True,
    )
    model = nn.TransformerEncoder(encoder_layer, num_layers=n_layers).to(dev, dtype=torch_dtype)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

    x = torch.randn(batch_size, seq_len, d_model, device=dev, dtype=torch_dtype)
    target = torch.randn(batch_size, seq_len, d_model, device=dev, dtype=torch_dtype)

    def _step():
        optim.zero_grad(set_to_none=True)
        out = model(x)
        loss = (out - target).pow(2).mean()
        loss.backward()
        optim.step()
        return float(loss.detach().to(torch.float32).item())

    _step()  # compile/lazy initialization
    for _ in range(max(0, warmup - 1)):
        _step()
    _sync(dev)

    def execute():
        last = 0.0
        for _ in range(steps):
            last = _step()
        return last
    last_loss, elapsed = _execute_region(execute, dev, _measure)

    tokens = float(batch_size * seq_len * steps)
    # Rough FLOP estimate: ~6 * params * tokens (fwd+bwd) for transformers.
    n_params = sum(p.numel() for p in model.parameters())
    flops = 6.0 * n_params * tokens

    return KernelResult(
        elapsed_s=elapsed, flops=flops, repetitions=steps,
        checksum=last_loss,
        work_amount=tokens, work_unit="tokens",
        workload_type="training",
        extra={"batch_size": batch_size, "seq_len": seq_len, "d_model": d_model,
               "n_heads": n_heads, "n_layers": n_layers, "dtype": dtype,
               "params": n_params, "steps_per_s": steps / elapsed if elapsed > 0 else 0.0},
    )


register("train_transformer", _train_transformer)


# ---------------------------------------------------------------------------
# Inference-like microbenchmark — token-by-token autoregressive loop
# ---------------------------------------------------------------------------

def _infer_autoregressive(device: str, batch_size: int = 4, prompt_len: int = 64,
                          gen_tokens: int = 64, d_model: int = 512,
                          n_heads: int = 8, n_layers: int = 2,
                          dtype: str = "float16", warmup: int = 1,
                          _measure: Optional[MeasureFn] = None) -> KernelResult:
    """Greedy autoregressive decode over a small Transformer. Work unit = tokens."""
    import torch
    from torch import nn

    dev = torch.device(device)
    torch_dtype = _torch_dtype(dtype)

    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=n_heads,
        dim_feedforward=4 * d_model, batch_first=True,
    )
    model = nn.TransformerEncoder(encoder_layer, num_layers=n_layers).to(dev, dtype=torch_dtype)
    model.eval()

    @torch.inference_mode()
    def _decode():
        ctx = torch.randn(batch_size, prompt_len, d_model, device=dev, dtype=torch_dtype)
        per_token_ms: list[float] = []
        for _ in range(gen_tokens):
            t_tok = time.perf_counter()
            out = model(ctx)
            next_tok = out[:, -1:, :]
            ctx = torch.cat([ctx, next_tok], dim=1)
            _sync(dev)
            per_token_ms.append((time.perf_counter() - t_tok) * 1000.0)
        return per_token_ms, float(ctx.float().mean().item())

    _decode()  # compile/lazy initialization
    for _ in range(max(0, warmup - 1)):
        _decode()
    _sync(dev)

    decoded, elapsed = _execute_region(_decode, dev, _measure)
    per_token_ms, checksum = decoded

    tokens = float(batch_size * gen_tokens)
    n_params = sum(p.numel() for p in model.parameters())
    # Inference FLOPs ~ 2 * params * tokens.
    flops = 2.0 * n_params * tokens

    per_token_ms_sorted = sorted(per_token_ms)
    p95 = per_token_ms_sorted[int(0.95 * (len(per_token_ms_sorted) - 1))] if per_token_ms_sorted else None
    mean_ms = (sum(per_token_ms) / len(per_token_ms)) if per_token_ms else None

    return KernelResult(
        elapsed_s=elapsed, flops=flops, repetitions=gen_tokens,
        checksum=checksum,
        work_amount=tokens, work_unit="tokens",
        workload_type="inference",
        latency_mean_ms=mean_ms, latency_p95_ms=p95,
        extra={"batch_size": batch_size, "prompt_len": prompt_len,
               "gen_tokens": gen_tokens, "d_model": d_model,
               "n_heads": n_heads, "n_layers": n_layers, "dtype": dtype,
               "params": n_params},
    )


register("infer_autoregressive", _infer_autoregressive)


# ---- example template for new kernels --------------------------------------
# def _my_kernel(device, **params) -> KernelResult:
#     ...do warmup, sync, time, count flops...
#     return KernelResult(elapsed_s=..., flops=..., work_amount=..., work_unit=...)
# register("my_kernel", _my_kernel)
