"""Подключение к Yandex Managed Service for YDB."""

import logging
import time
from dataclasses import dataclass

import ydb

from app.core.config import Settings
from app.schemas.health import DependencyStatus

logger = logging.getLogger(__name__)

PING_QUERY = "SELECT 1 AS ping"


@dataclass(frozen=True)
class YdbConnection:
    """Драйвер YDB и пул сессий, которые живут всё время работы приложения."""

    driver: ydb.Driver
    pool: ydb.SessionPool


def create_ydb_connection(settings: Settings) -> YdbConnection | None:
    """Подключиться к YDB и дождаться завершения discovery."""
    if not settings.ydb_configured:
        return None

    credentials: ydb.Credentials = (
        ydb.AuthTokenCredentials(settings.ydb_token)
        if settings.ydb_token
        else ydb.credentials_from_env_variables()
    )
    driver_config = ydb.DriverConfig(
        settings.ydb_endpoint,
        settings.ydb_database,
        credentials=credentials,
        root_certificates=ydb.load_ydb_root_certificate(),
    )
    driver = ydb.Driver(driver_config)
    driver.wait(timeout=settings.ydb_connect_timeout_seconds)

    return YdbConnection(driver=driver, pool=ydb.SessionPool(driver))


def close_ydb_connection(connection: YdbConnection | None) -> None:
    """Остановить пул сессий и драйвер YDB при остановке приложения."""
    if connection is None:
        return
    try:
        connection.pool.stop()
    finally:
        connection.driver.stop()


def probe_ydb(connection: YdbConnection | None, timeout: float) -> DependencyStatus:
    """Проверить доступность YDB простым запросом."""
    if connection is None:
        return DependencyStatus(status="not_configured")

    started_at = time.perf_counter()
    try:
        session = connection.pool.acquire(timeout=timeout)
        try:
            session.transaction().execute(
                PING_QUERY,
                commit_tx=True,
                settings=ydb.BaseRequestSettings().with_timeout(timeout),
            )
        finally:
            connection.pool.release(session)
    except Exception as exc:
        logger.warning("YDB недоступен: %s", exc)
        return DependencyStatus(status="unavailable", error=str(exc))

    return DependencyStatus(
        status="ok",
        latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )
