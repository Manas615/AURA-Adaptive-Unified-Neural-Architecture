import torch

from aura.models.adaptive_supernetwork import AdaptiveSuperNetwork
from aura.quantization.quantization import quantize_dynamic_int8


def test_dynamic_int8_heads_are_callable():
    model = AdaptiveSuperNetwork()
    quantized = quantize_dynamic_int8(model)
    output = quantized(torch.randn(1, 3, 32, 32), depth=3, channels=64)
    assert output["logits"].shape == (1, 100)
