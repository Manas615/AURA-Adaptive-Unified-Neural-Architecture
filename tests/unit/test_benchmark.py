import torch

from aura.models.adaptive_supernetwork import AdaptiveSuperNetwork
from aura.evaluation.benchmark_model import benchmark_config


def test_benchmark_small_smoke():
    model = AdaptiveSuperNetwork()
    result = benchmark_config(model, 3, 64, warmup=1, repeats=2)
    assert result["latency_ms_mean"] >= 0
    assert result["flops_status"] == "estimated"
    assert result["energy_status"] == "not-measured"
