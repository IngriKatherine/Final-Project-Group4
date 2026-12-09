"""
Chart CNN encoder: one chart image -> a vector of `embedding_dim` neurons for the main model.

The convolution blocks follow Ren et al. (2024, Figure 2): Conv 3x3 -> ReLU -> MaxPool 2x2 ->
BatchNorm, twice. Their classification head (P(price up)) is replaced by a dense embedding layer,
so the main model learns which chart patterns help the price forecast, end to end, by
backpropagation through the whole network.
"""
from __future__ import annotations

import torch
from torch import nn


class ChartEncoder(nn.Module):
    def __init__(self, height: int = 32, width: int = 60, channels=(32, 64),
                 embedding_dim: int = 32, dropout: float = 0.25):
        super().__init__()
        layers, c_in = [], 1
        for c_out in channels:
            layers += [nn.Conv2d(c_in, c_out, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(c_out)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1, height, width)).numel()
        self.embed = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(n_flat, embedding_dim), nn.ReLU())

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """img: (batch, H, W) uint8 or float in [0, 255] -> (batch, embedding_dim)."""
        x = img.float().div(255.0).unsqueeze(1)
        return self.embed(self.features(x))
