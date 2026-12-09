"""Базовая обратная модель для 12-резонаторного фильтра."""

import numpy as np
import torch
from torch import nn


class InverseCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 6
        for _ in range(5):
            layers.extend((nn.Conv1d(channels, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2)))
            channels = 64
        self.features = nn.Sequential(*layers, nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64 * 8, 512), nn.ReLU(),
                                  nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 30))

    def forward(self, inputs):
        return self.head(self.features(inputs))


def channels_from_s(s):
    """S11, S21, S22: чередующиеся действительные и мнимые части."""
    selected = s[:, (0, 1, 1), (0, 0, 1)]
    return torch.as_tensor(
        np.stack([part for column in selected.T for part in (column.real, column.imag)]),
        dtype=torch.float32,
    )
