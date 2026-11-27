"""Adaptive classification heads."""

import torch
from torch import nn


class ClassificationHead(nn.Module):
    def __init__(self, max_channels: int, num_classes: int = 100,
                 dropout: float = 0.0):
        super().__init__()
        self.max_channels = max_channels
        self.num_classes = num_classes
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(max_channels, num_classes)

    def forward(self, x: torch.Tensor, channels: int) -> torch.Tensor:
        if channels > self.max_channels:
            raise ValueError("channels exceeds classification head capacity")
        x = self.dropout(x)
        if hasattr(self.fc, "_packed_params"):
            if x.shape[-1] < self.max_channels:
                x = torch.nn.functional.pad(
                    x, (0, self.max_channels - x.shape[-1]))
            return self.fc(x)
        weight = self.fc.weight[:, :channels]
        if channels == self.max_channels:
            return self.fc(x)
        return torch.nn.functional.linear(x, weight, self.fc.bias)

