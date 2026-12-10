"""Подключение к Yandex Managed Service for YDB."""

import base64
import json
import logging
import shlex
import subprocess
import time
from dataclasses import dataclass
from typing import Any

import ydb

from app.core.config import Settings
from app.schemas.health import DependencyStatus

logger = logging.getLogger(__name__)

PING_QUERY = "SELECT 1 AS ping"

#: IAM-токен Yandex Cloud живёт около 12 часов; столько же берём по умолчанию.
DEFAULT_IAM_TOKEN_TTL_SECONDS = 12 * 60 * 60


def token_ttl_seconds(token: str) -> float:
    """Срок жизни IAM-токена из JWT-полезной нагрузки (``exp``).

    ``yc iam create-token`` отдаёт JWT вида ``t1.<payload>.<signature>``. Если
    разобрать полезную нагрузку не удалось, считаем, что токен живёт 12 часов.
    """
    try:
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        ttl = float(claims["exp"]) - time.time()
    except (IndexError, KeyError, TypeError, ValueError):
        return float(DEFAULT_IAM_TOKEN_TTL_SECONDS)
    return ttl if ttl > 0 else float(DEFAULT_IAM_TOKEN_TTL_SECONDS)


class CommandTokenCredentials(ydb.AbstractExpiringTokenCredentials):
    """IAM-токен из внешней команды с автоматическим перевыпуском.

    Наследник ``AbstractExpiringTokenCredentials``: YDB SDK кэширует токен,
    обновляет его в фоне до истечения срока и снова спрашивает команду, когда
    срок закончился. Локальный запуск больше не зависит от ``task token``.
    """

    def __init__(self, command: str, timeout: float = 20.0) -> None:
        super().__init__()
        self._command = shlex.split(command)
        if not self._command:
            raise ValueError("Пустая команда выпуска IAM-токена")
        self._timeout = timeout
        self.extra_error_message = (
            "Проверьте, что команда выпуска IAM-токена доступна и авторизована: "
            f"`{command}`"
        )

    def _make_token_request(self) -> dict[str, Any]:
        """Выполнить команду и вернуть токен в формате, который ждёт SDK."""
        try:
            completed = subprocess.run(
                self._command,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                f"Не удалось выполнить `{self._command[0]}`: {exc}"
            ) from exc

        token = completed.stdout.strip()
        if completed.returncode != 0 or not token:
            details = completed.stderr.strip() or f"код возврата {completed.returncode}"
            raise RuntimeError(f"Команда выпуска IAM-токена вернула ошибку: {details[:500]}")

        return {"access_token": token, "expires_in": token_ttl_seconds(token)}


def build_credentials(settings: Settings) -> ydb.Credentials:
    """Выбрать способ аутентификации в YDB.

    Приоритет:

    1. ``CASE02_YDB_TOKEN`` — статический IAM-токен (CI, короткие сессии);
    2. ``CASE02_YDB_TOKEN_COMMAND`` — команда выпуска с автообновлением (локально);
    3. окружение: ``YDB_METADATA_CREDENTIALS=1`` в Serverless Container,
       ключ сервисного аккаунта или метаданные по умолчанию.
    """
    if settings.ydb_token:
        logger.info("YDB: используется статический IAM-токен из CASE02_YDB_TOKEN")
        return ydb.AuthTokenCredentials(settings.ydb_token)

    if settings.ydb_token_command:
        logger.info(
            "YDB: IAM-токен выпускает команда `%s`, обновление автоматическое",
            settings.ydb_token_command,
        )
        return CommandTokenCredentials(
            settings.ydb_token_command,
            timeout=settings.ydb_token_command_timeout_seconds,
        )

    logger.info("YDB: креды берутся из окружения (metadata или ключ сервисного аккаунта)")
    return ydb.credentials_from_env_variables()


@dataclass(frozen=True)
class YdbConnection:
    """Драйвер YDB и пул сессий, которые живут всё время работы приложения."""

    driver: ydb.Driver
    pool: ydb.SessionPool


def create_ydb_connection(settings: Settings) -> YdbConnection | None:
    """Подключиться к YDB и дождаться завершения discovery."""
    if not settings.ydb_configured:
        return None

    credentials = build_credentials(settings)
    driver_config = ydb.DriverConfig(
        settings.ydb_endpoint,
        settings.ydb_database,
        credentials=credentials,
        root_certificates=ydb.load_ydb_root_certificate(),
    )
    driver = ydb.Driver(driver_config)
    try:
        driver.wait(timeout=settings.ydb_connect_timeout_seconds)
    except Exception:
        driver.stop()
        raise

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
