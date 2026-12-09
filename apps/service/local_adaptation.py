"""Экспериментальное локальное дообучение CNN на синтетике вокруг оценки."""

import copy
import time

import numpy as np
import torch
from torch import nn

from apps.training.case02.model import channels_from_s
from docs.case02_reference import POSITIONS, forward_s


def adapt(extractor, frequencies_hz, s, lower, upper, *, seed=42, rounds=2,
          synthetic_count=64, steps=20, radius=0.05, learning_rate=1e-4):
    """Дообучить копию головы для одного отклика; границы включают log(Q)."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lower.shape != (30,) or upper.shape != (30,) or not np.isfinite(lower).all()
            or not np.isfinite(upper).all() or np.any(lower >= upper)):
        raise ValueError('Ожидаются 30 пар конечных возрастающих границ')
    if (rounds < 1 or synthetic_count < 1 or steps < 1 or not np.isfinite(radius)
            or radius <= 0 or not np.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError('Число шагов, размер выборки, радиус и скорость должны быть положительными')
    frequencies = np.asarray(frequencies_hz, dtype=float)
    observed = np.asarray(s, dtype=np.complex128)
    best = extractor.extract(frequencies, observed)
    current = np.array([best['M'][i, j] for i, j in POSITIONS] + [np.log(best['Q'])])
    if np.any(current < lower) or np.any(current > upper):
        raise ValueError('Начальные параметры вне границ')
    best_error = best['complex_rmse']
    model = copy.deepcopy(extractor.model)
    for parameter in model.features.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=learning_rate)
    loss_fn = nn.HuberLoss()
    rng = np.random.default_rng(seed)
    interpolated = np.empty((len(extractor.grid), 2, 2), dtype=np.complex128)
    for i in range(2):
        for j in range(2):
            values = observed[:, i, j]
            interpolated[:, i, j] = (np.interp(extractor.grid, frequencies, values.real)
                                      + 1j * np.interp(extractor.grid, frequencies, values.imag))
    inputs = channels_from_s(interpolated).unsqueeze(0)
    history = []
    start = time.perf_counter()
    for iteration in range(rounds):
        targets = np.clip(rng.normal(current, radius * (upper - lower), size=(synthetic_count, 30)), lower, upper)
        features = []
        for values in targets:
            matrix = np.zeros((14, 14), dtype=float)
            for (i, j), value in zip(POSITIONS, values[:29]):
                matrix[i, j] = matrix[j, i] = value
            features.append(channels_from_s(forward_s(extractor.grid, matrix, float(np.exp(values[29])))))
        x = torch.stack(features)
        y = (torch.tensor(targets, dtype=torch.float32) - extractor.mean) / extractor.std
        model.train()
        for _ in range(steps):
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            candidate = (model(inputs)[0] * extractor.std + extractor.mean).numpy().astype(float)
        if not np.isfinite(candidate).all() or np.any(candidate < lower) or np.any(candidate > upper):
            history.append({'round': iteration + 1, 'accepted': False, 'reason': 'Предсказание вне границ'})
            break
        matrix = np.zeros((14, 14), dtype=float)
        for (i, j), value in zip(POSITIONS, candidate[:29]):
            matrix[i, j] = matrix[j, i] = value
        q = float(np.exp(candidate[29]))
        reconstructed = forward_s(frequencies, matrix, q)
        indices = (np.s_[:], [0, 1, 1], [0, 0, 1])
        error = float(np.sqrt(np.mean(np.abs(reconstructed[indices] - observed[indices]) ** 2)))
        accepted = np.isfinite(error) and error < best_error
        history.append({'round': iteration + 1, 'accepted': bool(accepted), 'complex_rmse': error})
        if not accepted:
            break
        best_error = error
        current = candidate
        best = {'M': matrix, 'Q': q, 's_reconstructed': reconstructed, 'complex_rmse': error}
    return {'result': best, 'history': history, 'seconds': time.perf_counter() - start,
            'seed': seed, 'synthetic_count': synthetic_count, 'steps': steps,
            'rounds': rounds, 'radius': radius, 'learning_rate': learning_rate}
