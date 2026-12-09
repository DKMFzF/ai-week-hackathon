"""Наполнение таблиц платформы СВЧ мок-данными (команда ``task db-seed``).

Данные лежат в ``app/db/mock_data.py``. Запуск идемпотентен: строки пишутся
через ``UPSERT`` по первичному ключу.

```bash
cd apps/service/backend
uv run python -m app.db.seed
```
"""

from __future__ import annotations

import logging

import ydb

from app.clients.ydb import YdbConnection, close_ydb_connection, create_ydb_connection
from app.core.config import Settings, get_settings
from app.db.mock_data import MOCK_ROWS
from app.db.schema import TABLES, Table

logger = logging.getLogger(__name__)


def upsert_statement(table: Table, columns: tuple[str, ...]) -> str:
    """UPSERT с параметрами.

    ``NOT NULL`` колонки (первичный ключ и обязательные поля) объявляются как есть,
    остальные — как ``Optional``, чтобы допускать NULL.
    """
    by_name = {column.name: column for column in table.columns}
    declares = []
    for name in columns:
        column = by_name[name]
        type_ = column.type if column.not_null else f"Optional<{column.type}>"
        declares.append(f"DECLARE ${name} AS {type_};")
    identifier = f"`{table.name}`" if table.quoted else table.name
    names = ", ".join(columns)
    values = ", ".join(f"${name}" for name in columns)
    return f"{' '.join(declares)}\nUPSERT INTO {identifier} ({names}) VALUES ({values});"


def seed(connection: YdbConnection, *, timeout: float) -> dict[str, int]:
    """Вставить мок-данные во все таблицы схемы. Возвращает число строк по таблицам."""
    request_settings = ydb.BaseRequestSettings().with_timeout(timeout)
    counts: dict[str, int] = {}
    session = connection.pool.acquire(timeout=timeout)
    try:
        for table in TABLES:
            rows = MOCK_ROWS.get(table.name, [])
            if not rows:
                continue
            columns = tuple(rows[0])
            prepared = session.prepare(
                upsert_statement(table, columns), settings=request_settings
            )
            for row in rows:
                parameters = {f"${name}": row[name] for name in columns}
                session.transaction().execute(
                    prepared, parameters, commit_tx=True, settings=request_settings
                )
            counts[table.name] = len(rows)
    finally:
        connection.pool.release(session)
    return counts


def seed_from_settings(settings: Settings) -> int:
    """Подключиться к YDB по настройкам и наполнить таблицы. Код возврата — как у процесса."""
    if not settings.ydb_configured:
        logger.error("YDB не настроен: заполните CASE02_YDB_ENDPOINT и CASE02_YDB_DATABASE.")
        return 1

    connection = create_ydb_connection(settings)
    if connection is None:
        logger.error("Не удалось подключиться к YDB.")
        return 1

    try:
        counts = seed(connection, timeout=settings.ydb_connect_timeout_seconds)
    finally:
        close_ydb_connection(connection)

    logger.info("Мок-данные записаны: %d таблиц.", len(counts))
    for name in sorted(counts):
        logger.info("  • %s: %d строк", name, counts[name])
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return seed_from_settings(get_settings())
    except Exception:
        logger.exception("Не удалось наполнить YDB мок-данными")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
