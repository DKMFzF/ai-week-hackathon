"""Создание и миграция схемы платформы СВЧ в YDB (команда ``task db-init``).

Применяет DDL из ``app/db/schema.py`` к базе YDB. Запуск идемпотентен: таблицы
создаются через ``CREATE TABLE IF NOT EXISTS``, а недостающие колонки
добавляются через ``ALTER TABLE ... ADD COLUMN`` (существующие данные
сохраняются). Тот же код выполняется при старте API в режиме
``CASE02_STORAGE_BACKEND=ydb``.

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
from app.db.schema import TABLES, Table

logger = logging.getLogger(__name__)

#: Дозаполнение колонок, появившихся позже строк (например, created_at).
BACKFILL_STATEMENTS: tuple[str, ...] = (
    "UPDATE object SET created_at = CurrentUtcTimestamp() WHERE created_at IS NULL;",
    "UPDATE run SET created_at = CurrentUtcTimestamp() WHERE created_at IS NULL;",
)


def table_columns(session: ydb.Session, table: Table, *, timeout: float) -> set[str]:
    """Имена колонок существующей таблицы: пустая выборка тоже отдаёт схему."""
    result_sets = session.transaction().execute(
        f"SELECT * FROM {table.identifier()} LIMIT 0;",
        commit_tx=True,
        settings=ydb.BaseRequestSettings().with_timeout(timeout),
    )
    return {column.name for column in result_sets[0].columns}


def ensure_schema(connection: YdbConnection, *, timeout: float) -> list[str]:
    """Создать таблицы и добавить недостающие колонки.

    Возвращает список выполненных ``ALTER TABLE``: пустой список означает, что
    схема уже актуальна.
    """
    request_settings = ydb.BaseRequestSettings().with_timeout(timeout)
    applied: list[str] = []
    session = connection.pool.acquire(timeout=timeout)
    try:
        for table in TABLES:
            session.execute_scheme(table.ddl(), settings=request_settings)
            existing = table_columns(session, table, timeout=timeout)
            for column in table.columns:
                if column.name in existing:
                    continue
                statement = (
                    f"ALTER TABLE {table.identifier()} "
                    f"ADD COLUMN {column.ddl().strip()};"
                )
                session.execute_scheme(statement, settings=request_settings)
                applied.append(statement)

        for statement in BACKFILL_STATEMENTS:
            session.transaction().execute(
                statement, commit_tx=True, settings=request_settings
            )
    finally:
        connection.pool.release(session)
    return applied


def init_schema(connection: YdbConnection, *, timeout: float) -> list[str]:
    """Применить DDL схемы к базе YDB и вернуть список миграций колонок."""
    return ensure_schema(connection, timeout=timeout)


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
        applied = init_schema(connection, timeout=settings.ydb_connect_timeout_seconds)
    finally:
        close_ydb_connection(connection)

    logger.info("Схема YDB применена: %d таблиц.", len(TABLES))
    for table in TABLES:
        logger.info("  • %s — %s", table.name, table.comment)
    if applied:
        logger.info("Добавлено колонок: %d", len(applied))
        for statement in applied:
            logger.info("  + %s", statement)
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
