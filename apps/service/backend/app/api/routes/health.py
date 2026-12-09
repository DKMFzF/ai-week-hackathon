"""Служебные маршруты."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request

from app import __version__
from app.clients.valkey import probe_valkey
from app.clients.ydb import probe_ydb
from app.core.config import Settings, get_settings
from app.schemas.health import DependenciesHealthResponse, HealthResponse

router = APIRouter(tags=["service"])


@router.get("/health", response_model=HealthResponse, summary="Проверить доступность API")
def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    return HealthResponse(
        service=settings.app_name,
        version=__version__,
        environment=settings.environment,
    )


@router.get(
    "/health/dependencies",
    response_model=DependenciesHealthResponse,
    summary="Проверить доступность хранилищ",
)
def dependencies_health(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> DependenciesHealthResponse:
    """Проверить Valkey и YDB, к которым подключён бэкенд."""
    valkey_status = probe_valkey(getattr(request.app.state, "valkey", None))
    ydb_status = probe_ydb(
        getattr(request.app.state, "ydb", None),
        timeout=settings.ydb_connect_timeout_seconds,
    )
    overall_status: Literal["ok", "degraded"] = (
        "ok" if valkey_status.status == "ok" and ydb_status.status == "ok" else "degraded"
    )

    return DependenciesHealthResponse(
        status=overall_status,
        valkey=valkey_status,
        ydb=ydb_status,
    )
