"""Pydantic-схемы объектов, версий и статичного расчёта."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Source = Literal["cst", "bench", "synthetic"]
AssemblyState = Literal["standalone", "in_assembly"]
TrustLevel = Literal["green", "yellow", "red", "unknown"]
ObjectStatus = Literal["ready", "running", "error", "draft"]
CheckStatus = Literal["pass", "fail", "unknown"]
RunStatus = Literal["done", "running", "error"]
ResonatorLevel = Literal["neutral", "warn", "alert"]


class ObjectCreate(BaseModel):
    """Поля создания объекта: всё, что нужно модулю статичного расчёта."""

    name: str = Field(min_length=1, max_length=120)
    n_resonators: int = Field(default=12, ge=2, le=24)
    f0_hz: float = Field(gt=0)
    bw_hz: float = Field(gt=0)
    channel_no: int | None = Field(default=None, ge=1, le=999)
    parent_assembly_id: str | None = Field(default=None, max_length=120)
    topology: list[list[int]] | None = None

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("название объекта не может быть пустым")
        return value

    @field_validator("parent_assembly_id")
    @classmethod
    def empty_parent(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @model_validator(mode="after")
    def check_bandwidth(self) -> ObjectCreate:
        if self.bw_hz >= self.f0_hz / 2:
            raise ValueError("полоса должна быть меньше половины центральной частоты")
        if self.topology is not None:
            for pair in self.topology:
                if len(pair) != 2:
                    raise ValueError("топология задаётся парами узлов [a, b]")
        return self


class VersionSummary(BaseModel):
    """Краткие данные версии для таймлайна и списка объектов."""

    id: str
    label: str
    note: str
    source: Source | None = None
    sample_no: str | None = None
    assembly_state: AssemblyState | None = None
    change_note: str | None = None
    s2p_filename: str | None = None
    created_at: datetime
    status: ObjectStatus
    trust: TrustLevel | None = None


class ObjectView(BaseModel):
    """Объект с версиями и последним уровнем доверия."""

    id: str
    name: str
    n_resonators: int
    f0_hz: float
    bw_hz: float
    channel_no: int | None = None
    parent_assembly_id: str | None = None
    topology: list[list[int]] = Field(default_factory=list)
    summary: str
    created_at: datetime
    status: ObjectStatus
    last_trust: TrustLevel | None = None
    #: Последняя версия допущена инженером к сборке (решение «допуск к сборке»).
    confirmed: bool = False
    versions: list[VersionSummary] = Field(default_factory=list)


class RunView(BaseModel):
    """Запуск модуля: статус, доверие и причина остановки."""

    id: str
    model: str
    status: RunStatus
    trust: TrustLevel | None = None
    trust_reason: str | None = None
    duration_ms: int | None = None
    error_text: str | None = None
    ml_result: dict | None = None
    created_at: datetime


class CheckView(BaseModel):
    kind: str
    title: str
    status: CheckStatus
    value: float | None = None
    threshold: float | None = None
    reason: str


class MaxDeviationView(BaseModel):
    index: int
    frequency_hz: int
    series: Literal["S11", "S21"]
    delta_db: float
    linear_error: float


class ChartView(BaseModel):
    frequencies_hz: list[int]
    s11_measured_db: list[float]
    s21_measured_db: list[float]
    s11_restored_db: list[float]
    s21_restored_db: list[float]
    max_deviation: MaxDeviationView


class ResonatorView(BaseModel):
    number: int
    detuning: float
    level: ResonatorLevel


class MatrixView(BaseModel):
    size: int
    n_resonators: int
    q: float
    values: list[list[float]]


class MetricsView(BaseModel):
    """Числовые метрики расчёта; None означает «нет данных»."""

    model_config = ConfigDict(extra="allow")

    q: float | None = None
    insertion_loss_db: float | None = None
    return_loss_db: float | None = None
    ripple_db: float | None = None
    in_band_points: int | None = None
    measured_f0_hz: float | None = None
    measured_bw_hz: float | None = None
    response_rms: float | None = None
    max_abs_error: float | None = None
    q_relative_change: float | None = None
    n_points: int | None = None


class AnalysisView(BaseModel):
    model: str
    model_title: str
    n_resonators: int
    trust: TrustLevel
    trust_reason: str
    metrics: MetricsView
    checks: list[CheckView]
    chart: ChartView
    matrix: MatrixView
    resonators: list[ResonatorView]
    ml_result: dict | None = None


class VersionView(BaseModel):
    """Версия объекта вместе с запуском и результатом статичного расчёта."""

    id: str
    object_id: str
    label: str
    note: str
    source: Source | None = None
    sample_no: str | None = None
    assembly_state: AssemblyState | None = None
    change_note: str | None = None
    s2p_filename: str | None = None
    created_at: datetime
    object: ObjectView
    run: RunView | None = None
    analysis: AnalysisView | None = None


JournalKind = Literal[
    "object.created",
    "version.created",
    "version.rejected",
    "run.completed",
    "run.failed",
    "decision.accepted",
]


class JournalEntryView(BaseModel):
    """Событие журнала: что произошло, с каким объектом и версией."""

    id: str
    created_at: datetime
    kind: JournalKind | str
    title: str
    description: str | None = None
    object_id: str | None = None
    object_name: str | None = None
    version_id: str | None = None
    version_label: str | None = None
    run_id: str | None = None
    trust: TrustLevel | None = None
    actor: str | None = None


class DecisionCreate(BaseModel):
    """Решение инженера по версии."""

    action: Literal["accept_for_assembly"] = "accept_for_assembly"
    comment: str | None = Field(default=None, max_length=500)
    compare_with: str | None = None


class DecisionView(BaseModel):
    id: str
    version_id: str
    action: str
    comment: str | None = None
    based_on: str | None = None
    actor: str | None = None
    created_at: datetime
