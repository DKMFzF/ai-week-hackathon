"""Создание таблиц платформы СВЧ в YDB (команда ``task db-init``).

Применяет DDL из ``app/db/schema.py`` к базе YDB. Запуск идемпотентен:
каждая таблица создаётся через ``CREATE TABLE IF NOT EXISTS``.

```bash
cd apps/service/backend
uv run python -m app.db.init_tables
```
"""

from __future__ import annotations

import logging

import ydb

from app.clients.ydb import YdbConnection, close_ydb_connection, create_ydb_connection
from app.core.config import Settings, get_settings
from app.db.schema import TABLES, create_statements

logger = logging.getLogger(__name__)


def init_schema(connection: YdbConnection, *, timeout: float) -> list[str]:
    """Применить DDL схемы к базе YDB и вернуть список выполненных запросов."""
    statements = create_statements()
    request_settings = ydb.BaseRequestSettings().with_timeout(timeout)
    session = connection.pool.acquire(timeout=timeout)
    try:
        for statement in statements:
            session.execute_scheme(statement, settings=request_settings)
    finally:
        connection.pool.release(session)
    return statements


def init_schema_from_settings(settings: Settings) -> int:
    """Подключиться к YDB по настройкам и создать таблицы. Код возврата — как у процесса."""
    if not settings.ydb_configured:
        logger.error("YDB не настроен: заполните CASE02_YDB_ENDPOINT и CASE02_YDB_DATABASE.")
        return 1

    connection = create_ydb_connection(settings)
    if connection is None:
        logger.error("Не удалось подключиться к YDB.")
        return 1

    try:
        init_schema(connection, timeout=settings.ydb_connect_timeout_seconds)
    finally:
        close_ydb_connection(connection)

    logger.info("Схема YDB применена: %d таблиц.", len(TABLES))
    for table in TABLES:
        logger.info("  • %s — %s", table.name, table.comment)
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return init_schema_from_settings(get_settings())
    except Exception:
        logger.exception("Не удалось инициализировать схему YDB")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
