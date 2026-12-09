"""Ограниченное уточнение M и Q по комплексной невязке отклика."""

import time

import numpy as np
from scipy.optimize import least_squares

from docs.case02_reference import POSITIONS, forward_s, validate_parameters


def refine(frequencies_hz, s, matrix, q, lower, upper, *, max_nfev=100):
    """Начальное M/Q и границы для 29 элементов и log(Q); частоты в Гц."""
    validate_parameters(matrix, q)
    frequencies = np.asarray(frequencies_hz, dtype=float)
    measured = np.asarray(s, dtype=np.complex128)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if lower.shape != (30,) or upper.shape != (30,) or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower >= upper):
        raise ValueError('Границы должны содержать 30 конечных возрастающих пар')
    if (frequencies.ndim != 1 or len(frequencies) < 2 or measured.shape != (len(frequencies), 2, 2)
            or not np.isfinite(frequencies).all() or np.any(frequencies <= 0)
            or np.any(np.diff(frequencies) <= 0) or not np.isfinite(measured).all()):
        raise ValueError('Ожидаются возрастающие частоты в Гц и конечные S формы (F, 2, 2)')
    if max_nfev < 1:
        raise ValueError('max_nfev должен быть положительным')
    initial = np.array([matrix[i, j] for i, j in POSITIONS] + [np.log(q)])
    if np.any(initial < lower) or np.any(initial > upper):
        raise ValueError('Начальные параметры вне границ')
    selected = measured[:, [0, 1, 1], [0, 0, 1]]
    calls = 0

    def unpack(values):
        m = np.zeros((14, 14), dtype=float)
        for (i, j), value in zip(POSITIONS, values[:29]):
            m[i, j] = m[j, i] = value
        return m, float(np.exp(values[29]))

    def residual(values):
        nonlocal calls
        m, quality = unpack(values)
        calls += 1
        calculated = forward_s(frequencies, m, quality)[:, [0, 1, 1], [0, 0, 1]]
        difference = calculated - selected
        return np.concatenate((difference.real.ravel(), difference.imag.ravel()))

    start = time.perf_counter()
    initial_residual = residual(initial)
    result = least_squares(residual, initial, bounds=(lower, upper), method='trf',
                           x_scale=upper - lower, max_nfev=max_nfev)
    final_m, final_q = unpack(result.x)
    validate_parameters(final_m, final_q)
    reconstructed = forward_s(frequencies, final_m, final_q)
    calls += 1
    return {'M': final_m, 'Q': final_q, 's_reconstructed': reconstructed,
            'initial_complex_rmse': float(np.sqrt(np.mean(initial_residual ** 2) * 2)),
            'complex_rmse': float(np.sqrt(np.mean(np.abs(
                reconstructed[:, [0, 1, 1], [0, 0, 1]] - selected) ** 2))),
            'success': bool(result.success), 'status': int(result.status), 'message': result.message,
            'nfev': int(result.nfev), 'forward_calls': calls,
            'seconds': time.perf_counter() - start}
