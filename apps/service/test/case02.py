"""Извлечение M и Q обученной CNN. API не использует метки входного файла."""

import numpy as np
import torch

from docs.case02_reference import POSITIONS, forward_s, read_s2p
from apps.training.case02.model import InverseCNN, channels_from_s


class Extractor:
    def __init__(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        self.model = InverseCNN()
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()
        self.mean = checkpoint['target_mean']
        self.std = checkpoint['target_std']
        self.grid = np.asarray(checkpoint['frequencies_hz'], dtype=np.float64)

    def extract(self, frequencies_hz, s):
        frequencies = np.asarray(frequencies_hz, dtype=np.float64)
        s = np.asarray(s, dtype=np.complex128)
        if (frequencies.ndim != 1 or len(frequencies) < 2 or s.shape != (len(frequencies), 2, 2)
                or not np.isfinite(frequencies).all() or not np.isfinite(s).all()
                or np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0)):
            raise ValueError('Ожидаются возрастающие частоты в Гц и конечные S формы (F, 2, 2)')
        if frequencies[0] > self.grid[0] or frequencies[-1] < self.grid[-1]:
            raise ValueError('Диапазон входных частот не покрывает сетку обучения; экстраполяция запрещена')
        interpolated = np.empty((len(self.grid), 2, 2), dtype=np.complex128)
        for i in range(2):
            for j in range(2):
                values = s[:, i, j]
                interpolated[:, i, j] = (np.interp(self.grid, frequencies, values.real)
                                          + 1j * np.interp(self.grid, frequencies, values.imag))
        with torch.no_grad():
            prediction = self.model(channels_from_s(interpolated).unsqueeze(0))[0]
            values = (prediction * self.std + self.mean).numpy().astype(np.float64)
        matrix = np.zeros((14, 14), dtype=np.float64)
        for (i, j), value in zip(POSITIONS, values[:29]):
            matrix[i, j] = matrix[j, i] = value
        q = float(np.exp(values[29]))
        reconstructed = forward_s(frequencies, matrix, q)
        selected = (np.s_[:], [0, 1, 1], [0, 0, 1])
        error = float(np.mean(np.abs(reconstructed[selected] - s[selected]) ** 2) ** 0.5)
        return {'M': matrix, 'Q': q, 's_reconstructed': reconstructed,
                'complex_rmse': error}

    def extract_file(self, path):
        frequencies, s = read_s2p(path)
        return self.extract(frequencies, s)
