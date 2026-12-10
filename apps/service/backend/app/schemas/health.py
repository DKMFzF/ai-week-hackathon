"""Схемы проверки доступности сервиса."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    version: str
    environment: str


DependencyState = Literal["ok", "unavailable", "not_configured"]


class DependencyStatus(BaseModel):
    """Состояние одного внешнего хранилища."""

    status: DependencyState
    latency_ms: float | None = None
    error: str | None = None


class DependenciesHealthResponse(BaseModel):
    """Состояние хранилищ, к которым подключён бэкенд."""

    status: Literal["ok", "degraded"]
    valkey: DependencyStatus
    ydb: DependencyStatus
