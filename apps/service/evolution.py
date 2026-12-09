"""Исследовательский поиск DE с последующим ограниченным TRF."""

import time

import numpy as np
from scipy.optimize import differential_evolution

from apps.service.refinement import refine
from docs.case02_reference import POSITIONS, forward_s, nominal_matrix


def search(frequencies_hz, s, lower, upper, *, seed=42, maxiter=2, popsize=2, max_nfev=100,
           initialization='random', refine_after=True):
    """Исследовать 29 элементов M и log(Q) в заданных границах."""
    frequencies = np.asarray(frequencies_hz, dtype=float)
    observed = np.asarray(s, dtype=np.complex128)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if (lower.shape != (30,) or upper.shape != (30,) or not np.isfinite(lower).all()
            or not np.isfinite(upper).all() or np.any(lower >= upper)):
        raise ValueError('Ожидаются 30 пар конечных возрастающих границ')
    if (frequencies.ndim != 1 or len(frequencies) < 2 or observed.shape != (len(frequencies), 2, 2)
            or not np.isfinite(frequencies).all() or np.any(frequencies <= 0)
            or np.any(np.diff(frequencies) <= 0) or not np.isfinite(observed).all()):
        raise ValueError('Ожидаются возрастающие частоты в Гц и конечные S формы (F, 2, 2)')
    if maxiter < 0 or popsize < 1 or max_nfev < 1:
        raise ValueError('Недопустимый бюджет оптимизации')
    if initialization not in ('random', 'nominal'):
        raise ValueError('Неизвестный способ инициализации')
    x0 = None
    if initialization == 'nominal':
        nominal = nominal_matrix()
        x0 = np.array([nominal[i, j] for i, j in POSITIONS] + [np.log(6000.)])
        if np.any(x0 < lower) or np.any(x0 > upper):
            raise ValueError('Номинальные M и Q=6000 находятся вне заданных границ')
    selected = observed[:, [0, 1, 1], [0, 0, 1]]
    calls = 0

    def unpack(values):
        matrix = np.zeros((14, 14), dtype=float)
        for (i, j), value in zip(POSITIONS, values[:29]):
            matrix[i, j] = matrix[j, i] = value
        return matrix, float(np.exp(values[29]))

    def objective(values):
        nonlocal calls
        matrix, q = unpack(values)
        calls += 1
        residual = forward_s(frequencies, matrix, q)[:, [0, 1, 1], [0, 0, 1]] - selected
        return float(0.5 * np.sum(np.abs(residual) ** 2))

    start = time.perf_counter()
    result = differential_evolution(objective, list(zip(lower, upper)), seed=seed,
                                    maxiter=maxiter, popsize=popsize, polish=False, workers=1, x0=x0)
    de_seconds = time.perf_counter() - start
    matrix, q = unpack(result.x)
    de_rmse = float(np.sqrt(2 * result.fun / selected.size))
    refined = refine(frequencies, observed, matrix, q, lower, upper, max_nfev=max_nfev) if refine_after else None
    return {'de': {'M': matrix, 'Q': q, 'complex_rmse': de_rmse, 'success': bool(result.success),
                   'message': result.message, 'forward_calls': calls, 'seconds': de_seconds,
                   'seed': seed, 'maxiter': maxiter, 'popsize': popsize,
                   'initialization': initialization},
            'trf': refined, 'total_seconds': de_seconds + (refined['seconds'] if refined else 0),
            'total_forward_calls': calls + (refined['forward_calls'] if refined else 0)}
