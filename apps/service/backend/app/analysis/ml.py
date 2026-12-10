"""Каталог методов и адаптер контракта extract_mq к ответу платформы."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from app.analysis.s2p import S2PData
from app.analysis.static import (
    STATIC_MODEL_ID,
    STATIC_MODEL_TITLE,
    StaticResult,
    _band_edges,
    _chart,
    _detuning_level,
    _s21_metrics,
)
from app.core.config import Settings

ROOT = Path(__file__).resolve().parents[5]


class IncompatibleModel(ValueError):
    """Вход или изделие противоречат паспорту метода."""


class MLMethodError(ValueError):
    """Ошибка вычисления с исходным ответом ML-плагина."""

    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        super().__init__((response.get("error") or {}).get("message", "Ошибка ML-модуля"))


class MLIncompatibleModel(IncompatibleModel):
    """Несовместимость с сохранением ответа ML-плагина."""

    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        super().__init__((response.get("error") or {}).get("message", "Ошибка ML-модуля"))


METHODS = {
    "cnn": "CNN",
    "trf": "TRF: несколько стартов",
    "cnn_trf": "CNN + TRF",
    "cnn_trf_upload": "CNN-TRF: CNN + TRF",
    "de": "Дифференциальная эволюция",
    "de_nominal": "Дифференциальная эволюция с номиналом",
    "de_trf": "Дифференциальная эволюция + TRF",
    "de_trf_nominal": "Дифференциальная эволюция с номиналом + TRF",
    "cnn_local": "CNN с локальной адаптацией",
    "jax_m0": "JAX: LM с номинала (M0)",
    "jax_m1": "JAX: CNN (M1)",
    "jax_m2": "JAX: CNN + LM (M2)",
    "jax_m2a": "JAX: CNN + Adam (M2a)",
    "jax_m3": "JAX: ансамбль + LM (M3)",
    "jax_m4": "JAX: CNN + гомотопия (M4)",
    "jax_m4s": "JAX: CNN + LM / гомотопия (M4′)",
    "jax_m0h": "JAX: номинал + гомотопия (M0h)",
    "jax_m0hs": "JAX: номинал + LM / гомотопия (M0h′)",
    "jax_q": "Квантовая голова + LM (Q, симулятор)",
    "jax_qc": "Классическая голова + LM (Qc)",
    "jax_qh": "Квантовая голова + гомотопия (Qh, симулятор)",
    "jax_qch": "Классическая голова + гомотопия (Qch)",
    "jax_qhs": "Квантовая голова + LM / гомотопия (Qh′, симулятор)",
    "jax_qchs": "Классическая голова + LM / гомотопия (Qch′)",
    "jax_qfilter": "Квантовая модель фильтра + LM (симулятор)",
}
CNN_METHODS = {"cnn", "cnn_trf", "cnn_trf_upload", "cnn_local"}
BOUNDED_METHODS = {"trf", "cnn_trf", "de", "de_nominal", "de_trf", "de_trf_nominal", "cnn_local"}
JAX_METHODS = {name for name in METHODS if name.startswith("jax_")}
JAX_CNN_METHODS = JAX_METHODS - {"jax_m0", "jax_m0h", "jax_m0hs"}
QUANTUM_HEAD_METHODS = {"jax_q", "jax_qc", "jax_qh", "jax_qch", "jax_qhs", "jax_qchs"}


def _file(value: str | None) -> Path | None:
    """Пути конфигурируются только сервером, никогда не поступают от клиента."""
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    return path if path.is_file() else None


def methods(settings: Settings) -> list[dict[str, Any]]:
    result = [
        {"id": STATIC_MODEL_ID, "title": STATIC_MODEL_TITLE, "available": True, "reason": None}
    ]
    for method, title in METHODS.items():
        missing = [name for name in ("torch", "skrf") if importlib.util.find_spec(name) is None]
        if method in JAX_METHODS:
            missing += [name for name in ("jax", "flax") if importlib.util.find_spec(name) is None]
        reason = f"Нет зависимостей: {', '.join(missing)}" if missing else None
        if reason is None and method in CNN_METHODS and _file(settings.ml_checkpoint) is None:
            reason = "Не заданы доступные веса CNN на сервере"
        if (
            reason is None
            and method in JAX_CNN_METHODS
            and _file(settings.ml_jax_checkpoint) is None
        ):
            reason = "Не заданы доступные веса JAX CNN на сервере"
        if (
            reason is None
            and method in (JAX_CNN_METHODS | {"jax_m0h", "jax_m0hs"})
            and importlib.util.find_spec("optax") is None
        ):
            reason = "Нет зависимости optax"
        if reason is None and method in ({"jax_m3"} | QUANTUM_HEAD_METHODS):
            weights = _file(settings.ml_jax_checkpoint).parent
            names = (
                ["cnn_seed1.npz", "cnn_seed2.npz", "sigma_z.json", "sigma_s.json"]
                if method == "jax_m3"
                else ["q_heads.npz"]
            )
            missing_files = [name for name in names if not (weights / name).is_file()]
            if missing_files:
                reason = "Нет файлов весов: " + ", ".join(missing_files)
        if reason is None and method in BOUNDED_METHODS and _file(settings.ml_bounds_file) is None:
            reason = "Не заданы границы параметров на сервере"
        result.append({"id": method, "title": title, "available": reason is None, "reason": reason})
    return result


def _bounds(settings: Settings) -> Any:
    path = _file(settings.ml_bounds_file)
    if path is None:
        return None
    bounds = np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=float)
    if bounds.shape != (2, 30) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("Границы сервера должны содержать два массива по 30 конечных чисел")
    return bounds.tolist()


def compatible_with_passport(record: dict[str, Any], passport: dict[str, Any]) -> bool:
    """Проверить характеристики объекта, от которых зависит применимость ML."""
    expected_edges = {(i, i + 1) for i in range(1, 12)} | {(2, 11), (3, 10), (4, 9), (5, 8)}
    edges = {tuple(sorted(pair)) for pair in record.get("topology", [])}
    return bool(
        record["n_resonators"] == 12
        and edges == expected_edges
        and np.isclose(record["f0_hz"], passport["f0_hz"], rtol=0, atol=1)
        and np.isclose(record["bw_hz"], passport["bw_hz"], rtol=0, atol=1)
    )


def ml_passport_applicable(record: dict[str, Any], source: str | None) -> bool:
    """Не предлагать ML-метод, если его паспорт недоступен или не подходит."""
    try:
        passport_path = ROOT / "modules" / "extract_mq" / "passport.json"
        passport = json.loads(passport_path.read_text(encoding="utf-8"))
        return source in passport["input_sources"] and compatible_with_passport(record, passport)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def analyze_ml(
    data: S2PData, record: dict[str, Any], source: str, method: str, settings: Settings
) -> StaticResult:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from modules.extract_mq.module import load_passport, run

    passport = load_passport()
    if not compatible_with_passport(record, passport):
        raise IncompatibleModel(
            "Топология, центральная частота или полоса не соответствуют паспорту ML"
        )
    checkpoint = settings.ml_jax_checkpoint if method in JAX_METHODS else settings.ml_checkpoint
    response = run(
        inputs={
            "s_params": {"f_hz": data.frequencies_hz, "s": data.s},
            "topology_id": passport["topology"]["id"],
            "source": source,
        },
        config={
            "method": method,
            "checkpoint": checkpoint,
            "bounds": _bounds(settings) if method in BOUNDED_METHODS else None,
        },
        passport=passport,
    )
    if response["status"] != "ok":
        error = response.get("error") or {}
        error_type = (
            MLIncompatibleModel if error.get("code") == "incompatible_model" else MLMethodError
        )
        raise error_type(response)
    matrix = np.asarray(response["coupling_matrix"]["M"])
    q = response["coupling_matrix"]["Q"]
    s = response["s_params"]["reconstructed"]
    reconstructed = np.asarray(s["real"]) + 1j * np.asarray(s["imag"])
    check_titles = {
        "conditions": "Условия применимости",
        "ranges": "Диапазоны параметров",
        "reconstruction": "Восстановление S",
        "stability": "Устойчивость",
    }
    checks = []
    for item in response["checks"]:
        details = item.get("details") or {}
        reason = details.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            reason = (
                "Проверка не выполнена или нет данных."
                if item["status"] == "unknown"
                else "Расчётный модуль не передал пояснение."
            )
        checks.append(
            {
                "kind": item["kind"],
                "title": check_titles[item["kind"]],
                "status": item["status"],
                "value": item.get("value"),
                "threshold": item.get("threshold"),
                "reason": reason,
            }
        )
    trust, reason = response["trust"]["status"], response["trust"]["reason"]
    metrics = _s21_metrics(data, f0_hz=record["f0_hz"], bw_hz=record["bw_hz"])
    s21_db = 20 * np.log10(np.maximum(np.abs(data.s[:, 1, 0]), 1e-15))
    edges = _band_edges(data.frequencies_hz, s21_db, int(np.argmax(s21_db)))
    metrics.update(
        {"q": q, "response_rms": response["metrics"]["complex_rmse"], "n_points": data.n_points,
         "measured_f0_hz": (edges[0] + edges[1]) / 2 if edges else None,
         "measured_bw_hz": edges[1] - edges[0] if edges else None}
    )
    payload = {
        "model": method,
        "model_title": METHODS[method],
        "n_resonators": 12,
        "trust": trust,
        "trust_reason": reason,
        "metrics": metrics,
        "checks": checks,
        "chart": _chart(data, reconstructed, f0_hz=record["f0_hz"], bw_hz=record["bw_hz"]),
        "matrix": {"size": 14, "n_resonators": 12, "q": q, "values": matrix.tolist()},
        "resonators": [
            {
                "number": i + 1,
                "detuning": float(matrix[i, i]),
                "level": _detuning_level(float(matrix[i, i])),
            }
            for i in range(12)
        ],
        "ml_result": response,
    }
    return StaticResult(payload=payload, trust=trust, trust_reason=reason)
