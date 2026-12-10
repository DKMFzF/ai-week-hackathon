"""Детерминированный расчёт эквивалентных параметров СВЧ-фильтра.

Модуль повторяет прямую модель из ``docs/case02_reference.py`` и не использует
ML/LLM: матрица M и добротность Q подбираются численно по загруженным
S-параметрам. Это «статичный» расчёт для демонстрационного сценария платформы.
"""

from app.analysis.reference import POSITIONS, forward_s, matrix_group_errors
from app.analysis.s2p import S2PData, S2PError, parse_s2p, validate_s2p
from app.analysis.static import STATIC_MODEL_ID, STATIC_MODEL_TITLE, analyze

__all__ = [
    "POSITIONS",
    "STATIC_MODEL_ID",
    "STATIC_MODEL_TITLE",
    "S2PData",
    "S2PError",
    "analyze",
    "forward_s",
    "matrix_group_errors",
    "parse_s2p",
    "validate_s2p",
]
