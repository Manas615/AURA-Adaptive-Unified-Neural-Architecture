import torch

from aura.training.distillation import distillation_loss
from aura.training.progressive_shrinking import ProgressiveShrinking


def test_distillation_loss_is_finite():
    student = torch.randn(4, 100)
    teacher = torch.randn(4, 100)
    labels = torch.randint(0, 100, (4,))
    loss = distillation_loss(student, teacher, labels)
    assert torch.isfinite(loss)


def test_progressive_schedule():
    schedule = ProgressiveShrinking([
        {"epoch_end": 2, "configurations": ["performance"]},
        {"epoch_end": 5, "configurations": ["performance", "ultra-light"]},
    ])
    assert schedule.stage_for_epoch(0)["configurations"] == ["performance"]
    assert schedule.stage_for_epoch(4)["configurations"][-1] == "ultra-light"
