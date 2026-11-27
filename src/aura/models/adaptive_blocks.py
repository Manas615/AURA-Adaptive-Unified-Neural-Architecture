"""Channel-sliced residual blocks used by the adaptive supernetwork."""

import torch
from torch import nn


class AdaptiveConvBlock(nn.Module):
    def __init__(self, max_channels: int = 512, stride: int = 1):
        super().__init__()
        self.max_channels = max_channels
        self.conv1 = nn.Conv2d(max_channels, max_channels, 3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(max_channels)
        self.conv2 = nn.Conv2d(max_channels, max_channels, 3, padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(max_channels)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride

        if stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(max_channels, max_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(max_channels),
            )

    def forward(self, x: torch.Tensor, channels: int) -> torch.Tensor:
        if channels < 1 or channels > self.max_channels:
            raise ValueError(f"channels must be in [1, {self.max_channels}], got {channels}")

        # Slice shared Conv2d/BN weights. The leading slices are one shared
        # subnetwork for every smaller width.
        weight1 = self.conv1.weight[:channels, :channels]
        weight1 = weight1 if channels == self.conv1.in_channels else weight1
        out = torch.nn.functional.conv2d(
            x, weight1, None, stride=self.stride, padding=1)
        out = torch.nn.functional.batch_norm(
            out,
            self.bn1.running_mean[:channels],
            self.bn1.running_var[:channels],
            self.bn1.weight[:channels],
            self.bn1.bias[:channels],
            self.training,
            self.bn1.momentum,
            self.bn1.eps,
        )
        out = self.relu(out)

        weight2 = self.conv2.weight[:channels, :channels]
        out = torch.nn.functional.conv2d(out, weight2, None, padding=1)
        out = torch.nn.functional.batch_norm(
            out,
            self.bn2.running_mean[:channels],
            self.bn2.running_var[:channels],
            self.bn2.weight[:channels],
            self.bn2.bias[:channels],
            self.training,
            self.bn2.momentum,
            self.bn2.eps,
        )

        if self.stride == 1:
            residual = x
        else:
            conv = self.shortcut[0]
            weight = conv.weight[:channels, :channels]
            residual = torch.nn.functional.conv2d(x, weight, None,
                                                   stride=self.stride)
            residual = torch.nn.functional.batch_norm(
                residual,
                self.shortcut[1].running_mean[:channels],
                self.shortcut[1].running_var[:channels],
                self.shortcut[1].weight[:channels],
                self.shortcut[1].bias[:channels],
                self.shortcut[1].training,
                self.shortcut[1].momentum,
                self.shortcut[1].eps,
            )
        return self.relu(out + residual)

