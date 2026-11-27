import torch

from aura.models.adaptive_supernetwork import AdaptiveSuperNetwork


def test_width_slicing_uses_shared_parameters():
    model = AdaptiveSuperNetwork().eval()
    stem_before = model.stem.weight.detach().clone()
    model(torch.randn(1, 3, 32, 32), 3, 64)
    model(torch.randn(1, 3, 32, 32), 12, 512)
    assert torch.equal(stem_before, model.stem.weight)
