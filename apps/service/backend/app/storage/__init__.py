"""Хранилище платформы: локальные JSON-файлы или YDB + Object Storage."""

from __future__ import annotations

import logging

from app.core.config import Settings
from app.storage.base import PlatformStore, StoreError, now_iso
from app.storage.local import LocalStore

__all__ = [
    "LocalStore",
    "PlatformStore",
    "StoreError",
    "create_store",
    "now_iso",
]

logger = logging.getLogger(__name__)


def create_store(settings: Settings, ydb_connection: object | None) -> PlatformStore:
    """Выбрать хранилище по настройкам.

    ``local`` — JSON-индекс и файлы в каталоге ``storage/``;
    ``ydb`` — строки в YDB, файлы в Object Storage. В режиме ``ydb`` схема
    проверяется и мигрирует при старте, чтобы новые колонки появились без
    отдельного запуска ``task db-init``.
    """
    if settings.storage_backend != "ydb":
        return LocalStore(settings.storage_dir)

    from app.clients.ydb import YdbConnection
    from app.db.init_tables import ensure_schema
    from app.storage.files import S3FileStorage
    from app.storage.ydb import YdbStore

    if not isinstance(ydb_connection, YdbConnection):
        raise StoreError(
            "CASE02_STORAGE_BACKEND=ydb, но подключение к YDB не установлено"
        )

    applied = ensure_schema(ydb_connection, timeout=settings.ydb_connect_timeout_seconds)
    if applied:
        logger.info("YDB: в схему добавлено колонок — %d", len(applied))

    files = S3FileStorage.from_settings(settings)
    return YdbStore(
        ydb_connection,
        files,
        timeout=settings.ydb_connect_timeout_seconds,
    )
