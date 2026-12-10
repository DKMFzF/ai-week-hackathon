"""Сгенерировать демонстрационный .s2p для статичного расчёта.

Файл строится прямой моделью кейса 02: 12 резонаторов, f0 = 12,73 ГГц,
полоса 36 МГц, Q = 20000 и небольшие расстройки резонаторов 3, 6 и 9, чтобы
на схеме резонаторов были видны разные уровни. Метки M и Q в файл не пишутся:
расчёт получает только частоты и S-параметры.

```bash
cd apps/service/backend
uv run python -m scripts.generate_sample_s2p
```
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.analysis.reference import forward_s
from app.analysis.static import synthesize_matrix

F0_HZ = 12.73e9
BW_HZ = 36e6
Q = 20_000.0
POINTS = 401
F_MIN, F_MAX = 12.60e9, 12.86e9
SAMPLE_NAME = "ku-12-channel-3.s2p"
NOISE_LEVEL = 5e-4
NOISE_SEED = 2026

REPO_ROOT = Path(__file__).resolve().parents[4]
TARGETS = (
    REPO_ROOT / "apps/service/frontend/public/samples" / SAMPLE_NAME,
    REPO_ROOT / "apps/service/backend/tests/fixtures" / SAMPLE_NAME,
)

HEADER = """! Синтетический пример для проверки статичного расчёта M и Q (кейс 02)
! 12 резонаторов, f0 = 12,73 ГГц, полоса = 36 МГц, Q ~ 20000
! Построен прямой моделью docs/case02_reference.py и дополнен небольшим шумом замера
! Метки M и Q в файл не пишутся: расчёт получает только частоты и S-параметры
# HZ S RI R 50
"""


def build_matrix() -> np.ndarray:
    """Матрица связи демонстрационного фильтра с расстройками трёх резонаторов."""
    matrix = synthesize_matrix(return_loss_db=20.0)
    matrix[2, 2] = 0.06
    matrix[5, 5] = -0.07
    matrix[8, 8] = 0.025
    return matrix


def render(frequencies: np.ndarray, s: np.ndarray) -> str:
    lines = [HEADER.rstrip("\n")]
    for frequency, point in zip(frequencies, s, strict=True):
        numbers = [
            point[0, 0].real,
            point[0, 0].imag,
            point[1, 0].real,
            point[1, 0].imag,
            point[0, 1].real,
            point[0, 1].imag,
            point[1, 1].real,
            point[1, 1].imag,
        ]
        lines.append(" ".join([f"{frequency:.6f}", *(f"{value:.9e}" for value in numbers)]))
    return "\n".join(lines) + "\n"


def main() -> int:
    matrix = build_matrix()
    frequencies = np.linspace(F_MIN, F_MAX, POINTS)
    s = forward_s(frequencies, matrix, Q, f0_hz=F0_HZ, bw_hz=BW_HZ)
    rng = np.random.default_rng(NOISE_SEED)
    noise = NOISE_LEVEL * (
        rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)
    ) / np.sqrt(2)
    content = render(frequencies, s + noise)
    for target in TARGETS:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        print(f"Записан {target} ({len(content.splitlines())} строк)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
