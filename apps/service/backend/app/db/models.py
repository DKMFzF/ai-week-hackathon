"""Pydantic-модели строк YDB.

Поля и enum-ы повторяют структуры из ``app/db/schema.py``. Соответствие
проверяется тестом ``tests/test_ydb_schema.py::test_models_match_schema``,
поэтому набор колонок таблиц и моделей не должен расходиться.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

Source = Literal["cst", "bench", "synthetic"]
AssemblyState = Literal["standalone", "in_assembly"]
ModuleLayer = Literal["base", "addon"]
ModelStatus = Literal["draft", "accepted", "archived"]
RunStatus = Literal["queued", "running", "done", "error"]
TrustLevel = Literal["green", "yellow", "red"]
CheckKind = Literal["conditions", "ranges", "reconstruction", "stability"]
ProposedBy = Literal["agent", "rule", "engineer"]
DecisionOutcome = Literal["accepted", "rejected", "pending"]
DataTypeCode = Literal[
    "s_params", "coupling_matrix", "spec_check", "compare_report", "trust_report"
]
MetricCode = Literal["insertion_loss", "return_loss", "rejection"]


class Object(BaseModel):
    """Объект — фильтр."""

    id: str
    name: str
    topology: list[Any] | None = None  # список пар узлов
    n_resonators: int | None = None
    f0_hz: float | None = None
    bw_hz: float | None = None
    target_m: Any | None = None
    parent_assembly_id: str | None = None
    channel_no: int | None = None
    created_at: datetime | None = None


class Requirement(BaseModel):
    """Требование ТЗ."""

    id: str
    object_id: str
    spec_rev: str | None = None
    metric: MetricCode | str | None = None
    limit: float | None = None
    unit: str | None = None
    f_from_hz: float | None = None
    f_to_hz: float | None = None
    method: str | None = None


class Version(BaseModel):
    """Версия объекта."""

    id: str
    object_id: str
    parent_version_id: str | None = None
    source: Source | None = None
    geometry: Any | None = None
    sample_no: str | None = None
    assembly_state: AssemblyState | None = None
    change_note: str | None = None
    s2p_path: str | None = None
    label: str | None = None
    note: str | None = None
    s2p_filename: str | None = None
    created_at: datetime | None = None


class DataType(BaseModel):
    """Тип данных результата."""

    code: DataTypeCode | str
    title: str | None = None
    units: str | None = None
    shape: str | None = None
    json_schema: Any | None = None


class Module(BaseModel):
    """Модуль."""

    id: str
    name: str | None = None
    layer: ModuleLayer | None = None
    input_types: list[str] | None = None
    output_types: list[str] | None = None


class Model(BaseModel):
    """Модель."""

    id: str
    module_id: str
    version: str | None = None
    parent_model_id: str | None = None
    weights_path: str | None = None
    recipe: Any | None = None
    passport: Any | None = None
    metrics: Any | None = None
    status: ModelStatus | None = None


class Dataset(BaseModel):
    """Обучающий набор."""

    id: str
    model_id: str
    sources: Any | None = None
    size: int | None = None
    param_ranges: Any | None = None
    seed: int | None = None


class Run(BaseModel):
    """Запуск."""

    id: str
    version_id: str
    model_id: str | None = None
    parent_run_id: str | None = None
    expect: str | None = None
    attempt_key: str | None = None
    config: Any | None = None
    status: RunStatus | None = None
    trust: TrustLevel | None = None
    trust_reason: str | None = None
    duration_ms: int | None = None
    error_text: str | None = None
    analysis_path: str | None = None
    ml_result: Any | None = None
    created_at: datetime | None = None


class Result(BaseModel):
    """Результат запуска."""

    id: str
    run_id: str
    data_type: DataTypeCode | str | None = None
    path: str | None = None
    metrics: Any | None = None
    is_stale: bool | None = None


class Check(BaseModel):
    """Проверка запуска."""

    id: str
    run_id: str
    kind: CheckKind | None = None
    value: float | None = None
    threshold: float | None = None
    passed: bool | None = None
    details: Any | None = None


class Decision(BaseModel):
    """Решение по версии."""

    id: str
    version_id: str
    run_id: str | None = None
    proposed_by: ProposedBy | None = None
    action: str | None = None
    params: Any | None = None
    explanation: str | None = None
    based_on: Any | None = None
    outcome: DecisionOutcome | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None


class JournalEntry(BaseModel):
    """Событие журнала платформы."""

    id: str
    created_at: datetime | None = None
    kind: str | None = None
    title: str | None = None
    description: str | None = None
    object_id: str | None = None
    object_name: str | None = None
    version_id: str | None = None
    version_label: str | None = None
    run_id: str | None = None
    trust: TrustLevel | None = None
    actor: str | None = None


class AgentSession(BaseModel):
    """Состояние агента по версии."""

    version_id: str
    session: Any | None = None
    updated_at: datetime | None = None


MODELS: dict[str, type[BaseModel]] = {
    "object": Object,
    "requirement": Requirement,
    "version": Version,
    "data_type": DataType,
    "module": Module,
    "model": Model,
    "dataset": Dataset,
    "run": Run,
    "result": Result,
    "check": Check,
    "decision": Decision,
    "journal": JournalEntry,
    "agent_session": AgentSession,
}
