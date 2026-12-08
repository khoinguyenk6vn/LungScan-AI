"""Lightweight Custom CNN baseline architecture for 3-class Lung CT classification."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Create a Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class CustomCNN(nn.Module):
    """4-block CNN with AdaptiveAvgPool2d, Dropout, and linear classifier for 3 CT classes."""

    def __init__(
        self,
        num_classes: int = 3,
        channels: Tuple[int, int, int, int] = (32, 64, 128, 256),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.features = nn.Sequential(
            _conv_block(3, c1),
            _conv_block(c1, c2),
            _conv_block(c2, c3),
            _conv_block(c3, c4),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)
