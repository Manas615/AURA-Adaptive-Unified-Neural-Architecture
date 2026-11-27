import torch

from aura.models.early_exit import EarlyExitPolicy


def test_calibrated_exit_threshold():
    policy = EarlyExitPolicy({"3": 0.9})
    logits = torch.tensor([[5.0, 0.0, 0.0]])
    prediction, confidence, exiting = policy.route(logits, 3)
    assert prediction.item() == 0
    assert confidence.item() >= 0.9
    assert exiting.item()
