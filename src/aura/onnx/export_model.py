"""Fixed-configuration wrapper for exporting a shared-weight subnet."""
import torch
from torch import nn

from aura.models import AdaptiveSuperNetwork


class FixedAURA(nn.Module):
    """Expose one depth/width choice as a logits-only static graph."""

    def __init__(self, model: AdaptiveSuperNetwork, depth: int, width: int):
        super().__init__()
        if depth < 3 or depth > model.max_depth:
            raise ValueError("depth must be between 3 and model.max_depth")
        if width not in (64, 128, 256, 512) or width > model.max_channels:
            raise ValueError("width must be one of the supported shared channel slices")
        self.model = model
        self.depth = int(depth)
        self.width = int(width)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images, depth=self.depth, channels=self.width)["logits"]
