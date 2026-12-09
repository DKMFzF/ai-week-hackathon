"""Доступ к размеченным примерам; метки никогда не входят во вход сети."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from docs.case02_reference import POSITIONS, read_labels, read_s2p
from .model import channels_from_s


def target_from_file(path):
    matrix, q = read_labels(path)
    return np.array([matrix[i, j] for i, j in POSITIONS] + [np.log(q)], dtype=np.float64)


class SyntheticDataset(Dataset):
    def __init__(self, root, split, limit=None):
        self.root = Path(root)
        info = json.loads((self.root / 'dataset_info.json').read_text(encoding='utf-8'))
        self.frequencies_hz = np.asarray(info['frequencies_hz'], dtype=np.float64)
        if self.frequencies_hz.shape != (256,) or not np.isfinite(self.frequencies_hz).all():
            raise ValueError('В dataset_info.json ожидается сетка из 256 конечных частот')
        with (self.root / f'manifest_{split}.csv').open(newline='', encoding='utf-8-sig') as file:
            rows = csv.DictReader(file)
            self.paths = []
            for row in rows:
                if limit is not None and len(self.paths) >= limit:
                    break
                self.paths.append(row['path'])
        if not self.paths:
            raise ValueError(f'Нет примеров в выборке {split}')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.root / self.paths[index]
        frequencies, s = read_s2p(path)
        if (frequencies.shape != self.frequencies_hz.shape
                or not np.allclose(frequencies, self.frequencies_hz, rtol=0, atol=1e-3)):
            raise ValueError(f'Частотная сетка отличается от dataset_info.json: {path}')
        if not np.isfinite(s).all():
            raise ValueError(f'S-параметры содержат NaN или Inf: {path}')
        return channels_from_s(s), torch.tensor(target_from_file(path), dtype=torch.float32)


def target_stats(dataset):
    # Вычисляем только на train, на тех же примерах, которые идут в обучение.
    count = 0
    mean = np.zeros(30)
    m2 = np.zeros(30)
    for path in dataset.paths:
        value = target_from_file(dataset.root / path)
        count += 1
        delta = value - mean
        mean += delta / count
        m2 += delta * (value - mean)
    std = np.sqrt(m2 / count)
    std[std < 1e-8] = 1.0
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)
