"""Экспериментальный классический TRF с несколькими начальными точками."""

import time

import numpy as np

from apps.service.refinement import refine
from docs.case02_reference import POSITIONS, nominal_matrix


def multistart(frequencies_hz, s, lower, upper, *, starts=3, seed=42, max_nfev=100):
    """Использовать номинальную точку и равномерные старты в заданных границах."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if (lower.shape != (30,) or upper.shape != (30,) or not np.isfinite(lower).all()
            or not np.isfinite(upper).all() or np.any(lower >= upper) or starts < 1):
        raise ValueError('Нужны 30 конечных пар границ и положительное число стартов')
    nominal = nominal_matrix()
    initial = np.array([nominal[i, j] for i, j in POSITIONS] + [np.log(6000.0)])
    if np.any(initial < lower) or np.any(initial > upper):
        raise ValueError('Номинальная точка вне границ')
    rng = np.random.default_rng(seed)
    initial_points = [initial] + [rng.uniform(lower, upper) for _ in range(starts - 1)]
    results, attempts = [], []
    start_time = time.perf_counter()
    for index, values in enumerate(initial_points):
        matrix = np.zeros((14, 14), dtype=float)
        for (i, j), value in zip(POSITIONS, values[:29]):
            matrix[i, j] = matrix[j, i] = value
        try:
            result = refine(frequencies_hz, s, matrix, float(np.exp(values[29])), lower, upper,
                            max_nfev=max_nfev)
            results.append(result)
            attempts.append({'index': index, 'success': result['success'], 'status': result['status'],
                             'complex_rmse': result['complex_rmse'], 'seconds': result['seconds'],
                             'forward_calls': result['forward_calls'], 'message': result['message']})
        except (ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            attempts.append({'index': index, 'success': False, 'error': str(exc)})
    converged = [result for result in results if result['success']]
    best = min(converged, key=lambda result: result['complex_rmse']) if converged else None
    return {'best': best, 'attempts': attempts, 'seed': seed,
            'seconds': time.perf_counter() - start_time}
