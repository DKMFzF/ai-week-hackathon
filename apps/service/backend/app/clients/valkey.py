"""Подключение к Yandex Managed Service for Valkey."""

import logging
import time
from pathlib import Path

from redis import Redis

from app.core.config import Settings
from app.schemas.health import DependencyStatus

logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[2]


def resolve_ca_cert_file(path: str | None) -> str | None:
    """Разрешить относительный путь к сертификату от корня бэкенда."""
    if path is None:
        return None
    cert_path = Path(path)
    if not cert_path.is_absolute():
        cert_path = BACKEND_ROOT / cert_path
    return str(cert_path)


def create_valkey_client(settings: Settings) -> Redis | None:
    """Создать клиент Valkey. Соединение открывается при первом запросе."""
    if not settings.valkey_configured:
        return None

    return Redis(
        host=settings.valkey_host,
        port=settings.valkey_port,
        username=settings.valkey_username,
        password=settings.valkey_password,
        db=settings.valkey_db,
        ssl=settings.valkey_tls,
        ssl_ca_certs=resolve_ca_cert_file(settings.valkey_ca_cert_file),
        ssl_check_hostname=settings.valkey_ssl_check_hostname,
        socket_timeout=settings.valkey_timeout_seconds,
        socket_connect_timeout=settings.valkey_timeout_seconds,
        decode_responses=True,
    )


def close_valkey_client(client: Redis | None) -> None:
    """Закрыть клиент Valkey при остановке приложения."""
    if client is None:
        return
    try:
        client.close()
    except Exception:
        logger.warning("Не удалось закрыть соединение с Valkey", exc_info=True)


def probe_valkey(client: Redis | None) -> DependencyStatus:
    """Проверить доступность Valkey командой PING."""
    if client is None:
        return DependencyStatus(status="not_configured")

    started_at = time.perf_counter()
    try:
        client.ping()
    except Exception as exc:
        logger.warning("Valkey недоступен: %s", exc)
        return DependencyStatus(status="unavailable", error=str(exc))

    return DependencyStatus(
        status="ok",
        latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )
