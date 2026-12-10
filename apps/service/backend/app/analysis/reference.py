"""Прямая модель фильтра на 12 резонаторов и метрики сравнения матриц.

Алгоритм перенесён из ``docs/case02_reference.py`` (приложение к кейсу 02),
но частота центра и полоса передаются явно: расчёт использует паспорт объекта,
а не зашитые константы.

Порядок узлов M: резонаторы 1..12, порт 1 (13), порт 2 (14), индексы с нуля.
Соглашение о знаках: ``A = R + U/(Q*FBW) + 1j*(Omega*U - M)``.
"""

from __future__ import annotations

import itertools

import numpy as np

# 29 независимых элементов матрицы 14×14 в порядке: диагональ, соседние связи,
# перекрёстные связи, связи с портами. Порты знак не меняют.
GROUPS: dict[str, list[tuple[int, int]]] = {
    "diagonal": [(i, i) for i in range(12)],
    "near": [(i, i + 1) for i in range(11)],
    "cross": [(1, 10), (2, 9), (3, 8), (4, 7)],
    "ports": [(0, 12), (11, 13)],
}
POSITIONS: list[tuple[int, int]] = [position for group in GROUPS.values() for position in group]

# Фазовый сдвиг (рад) и затухание (непер) входного и выходного участков.
# Значения из раздела 4.2 приложения кейса 02, одинаковые для обоих наборов.
PHASE_A = 0.0165
PHASE_B = 0.545
ETA_A = -0.00015
ETA_B = 0.0026

# 4096 наборов знаков 12 резонаторов; порты всегда +1.
SIGNS = np.array(
    [list(signs) + [1, 1] for signs in itertools.product((-1.0, 1.0), repeat=12)],
    dtype=np.float64,
)
SIGN_PRODUCTS = np.array([SIGNS[:, i] * SIGNS[:, j] for i, j in POSITIONS]).T


def forward_s(
    frequencies_hz: np.ndarray,
    matrix: np.ndarray,
    q: float,
    *,
    f0_hz: float,
    bw_hz: float,
) -> np.ndarray:
    """Прямой расчёт S-параметров (F, 2, 2) по матрице связи и добротности.

    ``f0_hz`` и ``bw_hz`` — центральная частота и полоса объекта. Порядок
    коэффициентов: ``s[:, 0, 0]`` — S11, ``s[:, 1, 0]`` — S21, ``s[:, 0, 1]`` —
    S12, ``s[:, 1, 1]`` — S22.
    """
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    q = float(q)
    fbw = bw_hz / f0_hz
    omega = (frequencies / f0_hz - f0_hz / frequencies) / fbw
    u = np.diag([1.0] * 12 + [0.0, 0.0])
    r = np.diag([0.0] * 12 + [1.0, 1.0])
    a = r + u / (q * fbw) + 1j * (omega[:, None, None] * u - matrix)
    rhs = np.broadcast_to(np.eye(14)[:, 12:], (len(frequencies), 14, 2))
    b = np.linalg.solve(a, rhs)[:, 12:, :]
    s = 2 * b
    s[:, 0, 0] = 1 - 2 * b[:, 0, 0]
    s[:, 1, 1] = 1 - 2 * b[:, 1, 1]
    phi = PHASE_A * omega + PHASE_B
    eta = ETA_A * omega + ETA_B
    d = np.exp(-eta - 1j * phi)
    return s * d[:, None, None] ** 2


def matrix_group_errors(m_true: np.ndarray, m_pred: np.ndarray) -> dict[str, float]:
    """MAE четырёх групп после одного общего согласования знаков.

    Перебираются все 4096 вариантов знаков резонаторов; выбирается набор с
    минимальной суммарной ошибкой 29 элементов (как в приложении кейса).
    """
    true_values = np.array([m_true[i, j] for i, j in POSITIONS], dtype=np.float64)
    pred_values = np.array([m_pred[i, j] for i, j in POSITIONS], dtype=np.float64)
    all_errors = np.abs(SIGN_PRODUCTS * true_values[None, :] - pred_values[None, :])
    best = int(np.argmin(all_errors.sum(axis=1)))

    errors: dict[str, float] = {}
    start = 0
    for name, positions in GROUPS.items():
        errors[name] = float(all_errors[best, start : start + len(positions)].mean())
        start += len(positions)
    return errors


def in_band_mask(frequencies_hz: np.ndarray, *, f0_hz: float, bw_hz: float) -> np.ndarray:
    """Маска точек в полосе пропускания объекта."""
    frequencies = np.asarray(frequencies_hz, dtype=np.float64)
    return np.abs(frequencies - f0_hz) <= bw_hz / 2


def db20(values: np.ndarray, *, floor_db: float = -80.0) -> np.ndarray:
    """Модуль в дБ с ограничением снизу, чтобы нули передаточной функции не ломали график."""
    magnitudes = np.abs(np.asarray(values, dtype=np.complex128))
    result = 20 * np.log10(np.maximum(magnitudes, 10 ** (floor_db / 20)))
    return np.clip(result, floor_db, 5.0)
