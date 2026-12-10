"""Проверки схемы данных YDB без подключения к облаку."""

from app.db.models import MODELS
from app.db.schema import TABLES, create_statements

EXPECTED_TABLES = {
    "object",
    "requirement",
    "version",
    "data_type",
    "module",
    "model",
    "dataset",
    "run",
    "result",
    "check",
    "decision",
    "journal",
    "agent_session",
}


def test_schema_has_expected_tables() -> None:
    assert {table.name for table in TABLES} == EXPECTED_TABLES


def test_create_statements_are_idempotent_ddl() -> None:
    statements = create_statements()
    assert len(statements) == len(TABLES)
    for statement in statements:
        assert statement.startswith("CREATE TABLE IF NOT EXISTS")
        assert "PRIMARY KEY" in statement


def test_foreign_keys_are_indexed() -> None:
    indexed = {
        table.name: {column for index in table.indexes for column in index.columns}
        for table in TABLES
    }
    assert indexed["requirement"] == {"object_id"}
    assert indexed["version"] == {"object_id"}
    assert indexed["run"] == {"version_id", "model_id"}
    assert indexed["result"] == {"run_id"}
    assert indexed["check"] == {"run_id"}
    assert indexed["model"] == {"module_id"}
    assert indexed["dataset"] == {"model_id"}
    assert indexed["decision"] == {"version_id"}
    assert indexed["journal"] == {"object_id"}


def test_reserved_table_name_is_quoted() -> None:
    check_table = next(table for table in TABLES if table.name == "check")
    assert check_table.ddl().splitlines()[0] == "CREATE TABLE IF NOT EXISTS `check` ("


def test_models_match_schema() -> None:
    assert set(MODELS) == EXPECTED_TABLES
    for table in TABLES:
        model = MODELS[table.name]
        assert set(model.model_fields) == {column.name for column in table.columns}


def test_mock_rows_cover_all_tables() -> None:
    from app.db.mock_data import MOCK_ROWS

    assert set(MOCK_ROWS) == EXPECTED_TABLES
    for table in TABLES:
        rows = MOCK_ROWS[table.name]
        assert rows, f"нет мок-данных для {table.name}"
        columns = {column.name for column in table.columns}
        for row in rows:
            assert set(row) <= columns
            assert row[table.primary_key[0]] is not None

