import torch

from aura.models.adaptive_supernetwork import AdaptiveSuperNetwork


def test_all_four_configs_forward():
    model = AdaptiveSuperNetwork().eval()
    configurations = [(3, 64), (5, 128), (8, 256), (12, 512)]
    for depth, width in configurations:
        output = model(torch.randn(2, 3, 32, 32), depth, width)
        assert output["logits"].shape == (2, 100)
        assert len(output["logits_by_exit"]) >= 1


def test_invalid_depth_and_width_are_rejected():
    model = AdaptiveSuperNetwork()
    try:
        model(torch.randn(1, 3, 32, 32), 2, 64)
        assert False
    except ValueError:
        pass
    try:
        model(torch.randn(1, 3, 32, 32), 3, 32)
        assert False
    except ValueError:
        pass
