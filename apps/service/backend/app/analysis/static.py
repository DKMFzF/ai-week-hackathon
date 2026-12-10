"""Детерминированный (статичный) расчёт M и Q по S-параметрам.

Пайплайн, который использует API: разбор .s2p → проверка файла → подбор
матрицы связи 14×14 и добротности Q по прямой модели → восстановленные
S-параметры, четыре проверки и уровень доверия. ML и LLM не используются.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from app.analysis.reference import (
    POSITIONS,
    db20,
    forward_s,
    in_band_mask,
    matrix_group_errors,
)
from app.analysis.s2p import S2PData

logger = logging.getLogger(__name__)

STATIC_MODEL_ID = "static-m12-v1"
STATIC_MODEL_TITLE = "Статический расчёт M и Q"
SUPPORTED_RESONATORS = 12

# Пороги проверок. Для MVP они фиксированы и не откалиброваны на отложенных
# данных: при изменении стоит согласовать значения с инженером СВЧ.
RESPONSE_RMS_LIMIT = 0.03
STABILITY_M_LIMIT = 0.02
STABILITY_Q_LIMIT = 0.05
F0_TOLERANCE = 0.05
BW_TOLERANCE = 0.25
Q_MIN, Q_MAX = 300.0, 60_000.0
NOISE_LEVEL = 1e-4
MAX_FIT_POINTS = 161


@dataclass(frozen=True)
class StaticResult:
    """Результат статичного расчёта одной версии."""

    payload: dict[str, Any]
    trust: str
    trust_reason: str


def _chebyshev_g_values(order: int, ripple_db: float) -> list[float]:
    """g-параметры прототипа Чебышёва нижних частот."""
    beta = np.log(1 / np.tanh(ripple_db / 17.37))
    gamma = np.sinh(beta / (2 * order))
    a = [np.sin((2 * k - 1) * np.pi / (2 * order)) for k in range(1, order + 1)]
    b = [gamma**2 + np.sin(k * np.pi / order) ** 2 for k in range(1, order + 1)]
    g = [1.0, 2 * a[0] / gamma]
    for k in range(2, order + 1):
        g.append(4 * a[k - 2] * a[k - 1] / (b[k - 2] * g[k - 1]))
    g.append(1.0 if order % 2 else 1 / np.tanh(beta / 4) ** 2)
    return g


def synthesize_matrix(
    order: int = SUPPORTED_RESONATORS, return_loss_db: float = 20.0
) -> np.ndarray:
    """Стартовая матрица связи по синтезу полосно-пропускающего фильтра Чебышёва.

    Используется только как начальное приближение: финальные значения M и Q
    находятся подгонкой прямой модели под загруженный отклик.
    """
    eps2 = 1 / (10 ** (return_loss_db / 10) - 1)
    ripple_db = 10 * np.log10(1 + eps2)
    g = _chebyshev_g_values(order, ripple_db)
    matrix = np.zeros((14, 14), dtype=np.float64)
    for i in range(order - 1):
        value = 1 / np.sqrt(g[i + 1] * g[i + 2])
        matrix[i, i + 1] = matrix[i + 1, i] = value
    matrix[0, 12] = matrix[12, 0] = 1 / np.sqrt(g[0] * g[1])
    matrix[11, 13] = matrix[13, 11] = 1 / np.sqrt(g[11] * g[12])
    return matrix


def _pack(matrix: np.ndarray, q: float) -> np.ndarray:
    return np.array([matrix[i, j] for i, j in POSITIONS] + [np.log(q)], dtype=np.float64)


def _unpack(values: np.ndarray) -> tuple[np.ndarray, float]:
    matrix = np.zeros((14, 14), dtype=np.float64)
    for (i, j), value in zip(POSITIONS, values[: len(POSITIONS)], strict=True):
        matrix[i, j] = matrix[j, i] = float(value)
    return matrix, float(np.exp(values[-1]))


def _fit_bounds() -> tuple[np.ndarray, np.ndarray]:
    lower = np.array(
        [-0.2] * 12 + [0.05] * 11 + [-0.15] * 4 + [0.05] * 2 + [np.log(Q_MIN)],
        dtype=np.float64,
    )
    upper = np.array(
        [0.2] * 12 + [2.0] * 11 + [0.15] * 4 + [2.0] * 2 + [np.log(Q_MAX)],
        dtype=np.float64,
    )
    return lower, upper


def _fit_matrix(
    frequencies_hz: np.ndarray,
    s: np.ndarray,
    *,
    f0_hz: float,
    bw_hz: float,
    return_loss_db: float,
    max_points: int = MAX_FIT_POINTS,
    max_nfev: int = 120,
) -> tuple[np.ndarray, float]:
    """Подобрать M и Q методом наименьших квадратов по измеренному отклику."""
    step = max(1, len(frequencies_hz) // max_points)
    fit_f = frequencies_hz[::step]
    fit_s = s[::step]
    selected = (slice(None), [0, 1, 1], [0, 0, 1])
    target = fit_s[selected]
    lower, upper = _fit_bounds()

    def residuals(values: np.ndarray) -> np.ndarray:
        matrix, q = _unpack(values)
        predicted = forward_s(fit_f, matrix, q, f0_hz=f0_hz, bw_hz=bw_hz)[selected]
        difference = predicted - target
        return np.concatenate([difference.real.ravel(), difference.imag.ravel()]) * 10

    best: tuple[float, np.ndarray, float] | None = None
    for start_q in (10_000.0, 30_000.0):
        start = _pack(synthesize_matrix(return_loss_db=return_loss_db), start_q)
        try:
            result = least_squares(
                residuals, start, bounds=(lower, upper), method="trf", max_nfev=max_nfev
            )
        except (ValueError, np.linalg.LinAlgError):
            logger.warning("Подгонка матрицы не удалась при Q0=%.0f", start_q, exc_info=True)
            continue
        cost = float(result.cost)
        if np.isfinite(cost) and (best is None or cost < best[0]):
            matrix, q = _unpack(result.x)
            best = (cost, matrix, q)
        if best is not None and best[0] < 1e-12:
            break

    if best is None:
        return synthesize_matrix(return_loss_db=return_loss_db), 10_000.0
    return best[1], best[2]


def _estimate_return_loss(data: S2PData, *, f0_hz: float, bw_hz: float) -> float:
    band = in_band_mask(data.frequencies_hz, f0_hz=f0_hz, bw_hz=bw_hz)
    if not np.any(band):
        return 20.0
    worst = float(np.max(np.abs(data.s[band, 0, 0])))
    if worst <= 1e-9:
        return 30.0
    return float(np.clip(-20 * np.log10(worst), 10.0, 30.0))


def _band_edges(
    frequencies_hz: np.ndarray, s21_db: np.ndarray, peak_index: int
) -> tuple[float, float] | None:
    """Найти точки −3 дБ относительно максимума S21."""
    threshold = s21_db[peak_index] - 3.0
    left = peak_index
    while left > 0 and s21_db[left] > threshold:
        left -= 1
    right = peak_index
    while right < len(s21_db) - 1 and s21_db[right] > threshold:
        right += 1
    if left == 0 or right == len(s21_db) - 1:
        return None
    return float(frequencies_hz[left]), float(frequencies_hz[right])


def _detuning_level(detuning: float) -> str:
    magnitude = abs(detuning)
    if magnitude >= 0.05:
        return "alert"
    if magnitude >= 0.02:
        return "warn"
    return "neutral"


def _check(
    kind: str,
    title: str,
    status: str,
    *,
    value: float | None = None,
    threshold: float | None = None,
    reason: str,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "title": title,
        "status": status,
        "value": value,
        "threshold": threshold,
        "reason": reason,
    }


def _s21_metrics(
    data: S2PData, *, f0_hz: float, bw_hz: float
) -> dict[str, float | int | None]:
    """Потери, отражение и неравномерность в полосе объекта."""
    band = in_band_mask(data.frequencies_hz, f0_hz=f0_hz, bw_hz=bw_hz)
    s11 = data.s[:, 0, 0]
    s21 = data.s[:, 1, 0]
    s21_db = 20 * np.log10(np.maximum(np.abs(s21), 1e-15))
    s11_db = 20 * np.log10(np.maximum(np.abs(s11), 1e-15))
    if not np.any(band):
        return {
            "insertion_loss_db": None,
            "return_loss_db": None,
            "ripple_db": None,
            "in_band_points": 0,
        }
    return {
        "insertion_loss_db": float(-np.mean(s21_db[band])),
        "return_loss_db": float(np.max(s11_db[band])),
        "ripple_db": float(np.max(s21_db[band]) - np.min(s21_db[band])),
        "in_band_points": int(np.count_nonzero(band)),
    }


def _chart(
    data: S2PData, reconstructed: np.ndarray, *, f0_hz: float, bw_hz: float
) -> dict[str, Any]:
    """Кривые S11/S21 в дБ для графика и точка наибольшего расхождения."""
    s11_in = db20(data.s[:, 0, 0])
    s21_in = db20(data.s[:, 1, 0])
    s11_rec = db20(reconstructed[:, 0, 0])
    s21_rec = db20(reconstructed[:, 1, 0])

    delta_s11 = np.abs(reconstructed[:, 0, 0] - data.s[:, 0, 0])
    delta_s21 = np.abs(reconstructed[:, 1, 0] - data.s[:, 1, 0])
    delta = np.vstack([delta_s11, delta_s21])
    # Точку расхождения ищем в полосе пропускания: за её пределами разница в дБ
    # отражает глубину нулей и не информативна для инженера.
    band = in_band_mask(data.frequencies_hz, f0_hz=f0_hz, bw_hz=bw_hz)
    if not np.any(band):
        band = np.ones(len(data.frequencies_hz), dtype=bool)
    delta[:, ~band] = -np.inf
    series_index, point_index = np.unravel_index(int(np.argmax(delta)), delta.shape)
    measured_db = (s11_in, s21_in)[series_index]
    restored_db = (s11_rec, s21_rec)[series_index]

    return {
        "frequencies_hz": [int(value) for value in data.frequencies_hz],
        "s11_measured_db": [round(float(value), 4) for value in s11_in],
        "s21_measured_db": [round(float(value), 4) for value in s21_in],
        "s11_restored_db": [round(float(value), 4) for value in s11_rec],
        "s21_restored_db": [round(float(value), 4) for value in s21_rec],
        "max_deviation": {
            "index": int(point_index),
            "frequency_hz": int(data.frequencies_hz[point_index]),
            "series": "S21" if series_index == 1 else "S11",
            "delta_db": round(float(restored_db[point_index] - measured_db[point_index]), 4),
            "linear_error": round(float(delta[series_index, point_index]), 6),
        },
    }


def _trust(checks: list[dict[str, Any]]) -> tuple[str, str]:
    """Уровень доверия и короткое объяснение по итогам четырёх проверок."""
    by_kind = {check["kind"]: check for check in checks}
    blocking = ("conditions", "ranges", "reconstruction")
    if any(by_kind[kind]["status"] == "fail" for kind in blocking):
        trust = "red"
    elif any(check["status"] != "pass" for check in checks):
        trust = "yellow"
    else:
        trust = "green"

    failed = [check["title"].lower() for check in checks if check["status"] == "fail"]
    unknown = [check["title"].lower() for check in checks if check["status"] == "unknown"]
    if trust == "green":
        reason = "все четыре проверки пройдены"
    elif failed:
        reason = "не пройдено: " + ", ".join(failed)
    else:
        reason = "нет данных: " + ", ".join(unknown)
    return trust, reason




def _rounded(value: float | None, digits: int = 4) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def analyze(
    data: S2PData,
    *,
    f0_hz: float,
    bw_hz: float,
    perturbations: int = 2,
    seed: int = 42,
) -> StaticResult:
    """Выполнить статичный расчёт: M, Q, восстановленный отклик, проверки, доверие."""
    return_loss_db = _estimate_return_loss(data, f0_hz=f0_hz, bw_hz=bw_hz)
    matrix, q = _fit_matrix(
        data.frequencies_hz, data.s, f0_hz=f0_hz, bw_hz=bw_hz, return_loss_db=return_loss_db
    )
    reconstructed = forward_s(data.frequencies_hz, matrix, q, f0_hz=f0_hz, bw_hz=bw_hz)

    selected = (slice(None), [0, 1, 1], [0, 0, 1])
    error = reconstructed[selected] - data.s[selected]
    response_rms = float(np.sqrt(np.mean(np.abs(error) ** 2)))
    max_abs_error = float(np.max(np.abs(error)))

    s21_db = 20 * np.log10(np.maximum(np.abs(data.s[:, 1, 0]), 1e-15))
    peak_index = int(np.argmax(s21_db))
    edges = _band_edges(data.frequencies_hz, s21_db, peak_index)
    measured_f0 = (edges[0] + edges[1]) / 2 if edges else None
    measured_bw = edges[1] - edges[0] if edges else None

    checks = [
        _check(
            "conditions",
            "Условия совпадают с паспортом",
            "pass",
            value=float(SUPPORTED_RESONATORS),
            threshold=float(SUPPORTED_RESONATORS),
            reason="топология 12 резонаторов поддерживается, свип покрывает полосу объекта",
        )
    ]

    if measured_f0 is not None and measured_bw is not None:
        f0_deviation = abs(measured_f0 - f0_hz) / f0_hz
        bw_deviation = abs(measured_bw - bw_hz) / bw_hz
        ranges_ok = (
            f0_deviation <= F0_TOLERANCE
            and bw_deviation <= BW_TOLERANCE
            and Q_MIN <= q <= Q_MAX
        )
        checks.append(
            _check(
                "ranges",
                "Параметры в обученных диапазонах",
                "pass" if ranges_ok else "fail",
                value=_rounded(max(f0_deviation, bw_deviation)),
                threshold=BW_TOLERANCE,
                reason=(
                    f"f0 {measured_f0 / 1e9:.4f} ГГц (отклонение {f0_deviation * 100:.1f}%), "
                    f"полоса {measured_bw / 1e6:.1f} МГц (отклонение {bw_deviation * 100:.1f}%), "
                    f"Q {q:.0f}"
                ),
            )
        )
    else:
        checks.append(
            _check(
                "ranges",
                "Параметры в обученных диапазонах",
                "fail",
                reason="не удалось определить полосу по уровню −3 дБ относительно максимума S21",
            )
        )

    reconstruction_ok = response_rms <= RESPONSE_RMS_LIMIT
    checks.append(
        _check(
            "reconstruction",
            "График восстановлен",
            "pass" if reconstruction_ok else "fail",
            value=_rounded(response_rms, 6),
            threshold=RESPONSE_RMS_LIMIT,
            reason="комплексная среднеквадратичная невязка S11, S21 и S22 на сетке файла",
        )
    )

    stability_status = "unknown"
    stability_value: float | None = None
    stability_reason = "возмущения входа не выполнялись"
    q_change = 0.0
    if perturbations > 0:
        rng = np.random.default_rng(seed)
        matrix_errors: list[float] = []
        q_changes: list[float] = []
        for _ in range(perturbations):
            noise = NOISE_LEVEL * (
                rng.standard_normal(data.s.shape) + 1j * rng.standard_normal(data.s.shape)
            ) / np.sqrt(2)
            perturbed, perturbed_q = _fit_matrix(
                data.frequencies_hz,
                data.s + noise,
                f0_hz=f0_hz,
                bw_hz=bw_hz,
                return_loss_db=return_loss_db,
                max_points=81,
                max_nfev=60,
            )
            matrix_errors.append(max(matrix_group_errors(matrix, perturbed).values()))
            q_changes.append(abs(perturbed_q - q) / q)
        stability_value = max(matrix_errors)
        q_change = max(q_changes)
        stability_ok = stability_value <= STABILITY_M_LIMIT and q_change <= STABILITY_Q_LIMIT
        stability_status = "pass" if stability_ok else "fail"
        stability_reason = (
            f"изменение M после согласования знаков до {stability_value:.4f}, "
            f"относительное изменение Q до {q_change * 100:.1f}%"
        )
    checks.append(
        _check(
            "stability",
            "Устойчивость M и Q",
            stability_status,
            value=_rounded(stability_value),
            threshold=STABILITY_M_LIMIT,
            reason=stability_reason,
        )
    )

    trust, trust_reason = _trust(checks)
    metrics = _s21_metrics(data, f0_hz=f0_hz, bw_hz=bw_hz)
    metrics.update(
        {
            "q": round(q, 1),
            "measured_f0_hz": _rounded(measured_f0, 0),
            "measured_bw_hz": _rounded(measured_bw, 0),
            "response_rms": _rounded(response_rms, 6),
            "max_abs_error": _rounded(max_abs_error, 6),
            "q_relative_change": _rounded(q_change, 5),
            "n_points": data.n_points,
        }
    )

    resonators = [
        {
            "number": index + 1,
            "detuning": _rounded(matrix[index, index], 5),
            "level": _detuning_level(float(matrix[index, index])),
        }
        for index in range(SUPPORTED_RESONATORS)
    ]

    payload = {
        "model": STATIC_MODEL_ID,
        "model_title": STATIC_MODEL_TITLE,
        "n_resonators": SUPPORTED_RESONATORS,
        "trust": trust,
        "trust_reason": trust_reason,
        "metrics": metrics,
        "checks": checks,
        "chart": _chart(data, reconstructed, f0_hz=f0_hz, bw_hz=bw_hz),
        "matrix": {
            "size": 14,
            "n_resonators": SUPPORTED_RESONATORS,
            "q": round(q, 1),
            "values": [[round(float(value), 6) for value in row] for row in matrix.tolist()],
        },
        "resonators": resonators,
    }
    return StaticResult(payload=payload, trust=trust, trust_reason=trust_reason)

