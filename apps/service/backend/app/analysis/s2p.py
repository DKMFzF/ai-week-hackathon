"""Разбор и проверка файлов Touchstone (.s2p) для двухпортового устройства.

Поддерживаются форматы данных RI (действительная/мнимая части), MA (модуль и
фаза в градусах) и DB (дБ и фаза в градусах), единицы частоты HZ, KHZ, MHZ и
GHZ. Файл читается без внешних зависимостей: используются только numpy и
стандартная библиотека.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FREQUENCY_SCALE = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
DATA_FORMATS = {"RI", "MA", "DB"}

# Одна точка двухпортового файла: частота + 4 комплексных S-параметра.
VALUES_PER_POINT = 9


class S2PError(ValueError):
    """Ошибка разбора или проверки .s2p с перечнем причин для интерфейса."""

    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        super().__init__("; ".join(issues))


@dataclass(frozen=True)
class S2PData:
    """Разобранные S-параметры на исходной частотной сетке."""

    frequencies_hz: np.ndarray
    s: np.ndarray
    n_points: int
    n_ports: int
    frequency_unit: str
    data_format: str
    comments: list[str] = field(default_factory=list)


def _parse_options(line: str) -> dict[str, str]:
    """Разобрать строку опций Touchstone (``# HZ S RI R 50``)."""
    tokens = line.lstrip("#").split()
    options: dict[str, str] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index].upper()
        if token in FREQUENCY_SCALE:
            options["unit"] = token
        elif token in DATA_FORMATS:
            options["format"] = token
        elif token in {"S", "Y", "Z", "H", "G"}:
            options["parameter"] = token
        elif token == "R" and index + 1 < len(tokens):
            options["resistance"] = tokens[index + 1]
            index += 1
        index += 1
    return options


def _to_complex(first: np.ndarray, second: np.ndarray, data_format: str) -> np.ndarray:
    """Перевести пару чисел Touchstone в комплексный массив."""
    if data_format == "RI":
        return first + 1j * second
    angle = np.deg2rad(second)
    magnitude = 10 ** (first / 20) if data_format == "DB" else first
    return magnitude * np.exp(1j * angle)


def parse_s2p(content: bytes | str) -> S2PData:
    """Разобрать содержимое .s2p в частоты (Гц) и комплексный массив (F, 2, 2)."""
    text = (
        content.decode("utf-8-sig", errors="replace")
        if isinstance(content, bytes)
        else content.lstrip("\ufeff")
    )

    options: dict[str, str] = {"unit": "GHZ", "format": "MA", "parameter": "S"}
    comments: list[str] = []
    numbers: list[float] = []
    data_started = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("!"):
            comments.append(line.lstrip("! ").strip())
            continue
        if line.startswith("#"):
            options.update(_parse_options(line))
            continue
        if line.upper().startswith(("NOISE", "[NUMBER OF PORTS]", "[END]")):
            break
        # Комментарий может стоять в конце строки данных.
        data_part = line.split("!", 1)[0].strip()
        if not data_part:
            continue
        try:
            values = [float(token) for token in data_part.split()]
        except ValueError:
            if data_started:
                break
            continue
        numbers.extend(values)
        data_started = True

    issues: list[str] = []
    if options.get("parameter", "S") != "S":
        issues.append("ожидаются S-параметры (в строке опций указан другой тип)")
    if len(numbers) < VALUES_PER_POINT * 2:
        issues.append("в файле меньше двух частотных точек с S-параметрами")
    elif len(numbers) % VALUES_PER_POINT != 0:
        issues.append(
            "не удалось разобрать данные: ожидается 9 чисел на точку "
            "(частота и 4 комплексных S-параметра)"
        )
    if issues:
        raise S2PError(issues)

    frequency_unit = options.get("unit", "GHZ")
    data_format = options.get("format", "MA")
    rows = np.asarray(numbers, dtype=np.float64).reshape(-1, VALUES_PER_POINT)

    frequencies = rows[:, 0] * FREQUENCY_SCALE[frequency_unit]
    s = np.empty((len(rows), 2, 2), dtype=np.complex128)
    # Порядок значений в Touchstone для двух портов: S11, S21, S12, S22.
    s[:, 0, 0] = _to_complex(rows[:, 1], rows[:, 2], data_format)
    s[:, 1, 0] = _to_complex(rows[:, 3], rows[:, 4], data_format)
    s[:, 0, 1] = _to_complex(rows[:, 5], rows[:, 6], data_format)
    s[:, 1, 1] = _to_complex(rows[:, 7], rows[:, 8], data_format)

    return S2PData(
        frequencies_hz=frequencies,
        s=s,
        n_points=len(rows),
        n_ports=2,
        frequency_unit=frequency_unit,
        data_format=data_format,
        comments=comments,
    )


def validate_s2p(
    data: S2PData,
    *,
    f0_hz: float,
    bw_hz: float,
    min_points: int = 51,
    max_points: int = 100_001,
    max_passivity: float = 1.05,
) -> None:
    """Проверить сетку частот, конечность значений и покрытие полосы объекта.

    Ошибки собираются в один ``S2PError``: интерфейс показывает инженеру все
    причины сразу, а версия объекта при этом не создаётся.
    """
    issues: list[str] = []
    frequencies = data.frequencies_hz
    s = data.s

    if data.n_ports != 2:
        issues.append("ожидается двухпортовое устройство (2 порта)")
    if data.n_points < min_points:
        issues.append(f"слишком мало частотных точек: {data.n_points}, нужно не менее {min_points}")
    if data.n_points > max_points:
        issues.append(f"слишком много частотных точек: {data.n_points}")
    if not np.isfinite(frequencies).all():
        issues.append("в частотах встречаются NaN или Inf")
    elif np.any(frequencies <= 0):
        issues.append("частоты должны быть положительными")
    elif np.any(np.diff(frequencies) <= 0):
        issues.append("частоты должны строго возрастать")
    if not np.isfinite(s).all():
        issues.append("в S-параметрах встречаются NaN или Inf")
    else:
        peak = float(np.max(np.abs(s)))
        if peak > max_passivity:
            issues.append(
                f"модуль S-параметра {peak:.3f} превышает 1: файл не описывает пассивное устройство"
            )

    if np.isfinite(frequencies).all() and data.n_points:
        low, high = f0_hz - bw_hz / 2, f0_hz + bw_hz / 2
        tolerance = bw_hz * 0.05
        if frequencies[0] > low + tolerance or frequencies[-1] < high - tolerance:
            issues.append(
                "свип не покрывает полосу объекта: нужны частоты "
                f"от {low / 1e9:.4f} до {high / 1e9:.4f} ГГц"
            )

    if issues:
        raise S2PError(issues)
