"""Latency, parameter, FLOPs, memory, and model-size benchmarks."""

import time
from typing import Dict

import torch


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def estimate_conv_flops(model: torch.nn.Module, depth: int,
                        channels: int, input_size=(32, 32),
                        device=None) -> int:
    """Estimate FLOPs from the executed conv subnetwork; this is an estimate."""
    spatial = input_size[0]
    flops = 0
    stem_ops = 3 * channels * 3 * 3 * spatial * spatial
    flops += stem_ops
    current_spatial = spatial
    for index in range(depth):
        if index in (4, 8):
            current_spatial //= 2
        flops += 2 * channels * channels * 3 * 3 * current_spatial * current_spatial
        flops += channels * channels * 3 * 3 * current_spatial * current_spatial
        if index in (4, 8):
            flops += 2 * channels * channels * current_spatial * current_spatial
    flops += channels * 100
    return flops


@torch.inference_mode()
def benchmark_config(model, depth: int, channels: int,
                     warmup: int = 20, repeats: int = 100,
                     batch_size: int = 1, device=None) -> Dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    sample = torch.randn(batch_size, 3, 32, 32, device=device)

    for _ in range(warmup):
        model(sample, depth=depth, channels=channels)
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(sample, depth=depth, channels=channels)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1000.0)

    peak_memory_mb = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        model(sample, depth=depth, channels=channels)
        torch.cuda.synchronize()
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    latencies.sort()
    return {
        "depth": depth,
        "channels": channels,
        "latency_ms_mean": sum(latencies) / len(latencies),
        "latency_ms_median": latencies[len(latencies) // 2],
        "latency_ms_p50": latencies[len(latencies) // 2],
        "peak_memory_mb": peak_memory_mb,
        "peak_memory_status": "measured" if peak_memory_mb is not None else "unavailable",
        "flops_estimated": estimate_conv_flops(model, depth, channels),
        "flops_status": "estimated",
        "parameters_shared_supernetwork": count_parameters(model),
        "energy": None,
        "energy_status": "not-measured",
    }
