"""Схема данных платформы СВЧ для Yandex Managed Service for YDB.

Единый источник правды по структурам хранения: таблицы, колонки, первичные
ключи и вторичные индексы. Из описания генерируется DDL (YQL), который
применяется командой ``task db-init`` (см. ``app/db/init_tables.py``).

Связи «один ко многим»:

* ``object`` 1→* ``version``, ``requirement``;
* ``version`` 1→* ``run``, ``decision``, ``agent_session``;
* ``run`` 1→* ``result``, ``check``;
* ``module`` 1→* ``model``;
* ``model`` 1→* ``run``, ``dataset``;
* ``data_type`` 1→* ``result``.

Связи поддержаны глобальными вторичными индексами по колонкам-внешним ключам
(``object_id``, ``version_id``, ``run_id`` и т.д.).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Column:
    """Колонка таблицы. ``type`` — тип YQL (``Utf8``, ``Json``, ``Uint64``, ``Timestamp`` …).

    Массивы (``input_types[]``, ``output_types[]``) хранятся как ``Json``: этот YDB
    не принимает контейнерные типы (``List<…>``) в ``CREATE TABLE``.
    """

    name: str
    type: str
    not_null: bool = False

    def ddl(self) -> str:
        suffix = " NOT NULL" if self.not_null else ""
        return f"    {self.name} {self.type}{suffix}"


@dataclass(frozen=True)
class Index:
    """Вторичный индекс по внешнему ключу для выборок «один ко многим»."""

    name: str
    columns: tuple[str, ...]
    kind: str = "GLOBAL"

    def ddl(self) -> str:
        columns = ", ".join(self.columns)
        return f"    INDEX {self.name} {self.kind} ON ({columns})"


@dataclass(frozen=True)
class Table:
    """Таблица YDB: колонки, первичный ключ и вторичные индексы."""

    name: str
    comment: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]
    indexes: tuple[Index, ...] = field(default_factory=tuple)
    quoted: bool = False

    def identifier(self) -> str:
        """Имя таблицы; в кавычках, если совпадает с ключевым словом YQL."""
        return f"`{self.name}`" if self.quoted else self.name

    def ddl(self) -> str:
        """DDL таблицы в YQL. Повторный запуск безопасен (``IF NOT EXISTS``)."""
        parts = [column.ddl() for column in self.columns]
        parts.append(f"    PRIMARY KEY ({', '.join(self.primary_key)})")
        parts.extend(index.ddl() for index in self.indexes)
        body = ",\n".join(parts)
        return f"CREATE TABLE IF NOT EXISTS {self.identifier()} (\n{body}\n);"


OBJECT = Table(
    name="object",
    comment="Объект: топология, номиналы и канал фильтра.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("name", "Utf8", not_null=True),
        Column("topology", "Json"),
        Column("n_resonators", "Uint32"),
        Column("f0_hz", "Double"),
        Column("bw_hz", "Double"),
        Column("target_m", "Json"),
        Column("parent_assembly_id", "Utf8"),
        Column("channel_no", "Uint32"),
        Column("created_at", "Timestamp"),
    ),
    primary_key=("id",),
)

REQUIREMENT = Table(
    name="requirement",
    comment="Требование ТЗ: метрика, предел и диапазон частот.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("object_id", "Utf8", not_null=True),
        Column("spec_rev", "Utf8"),
        Column("metric", "Utf8"),
        Column("limit", "Double"),
        Column("unit", "Utf8"),
        Column("f_from_hz", "Double"),
        Column("f_to_hz", "Double"),
        Column("method", "Utf8"),
    ),
    primary_key=("id",),
    indexes=(Index("idx_requirement_object_id", ("object_id",)),),
)

VERSION = Table(
    name="version",
    comment="Версия объекта: источник, геометрия, образец, путь к S2P.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("object_id", "Utf8", not_null=True),
        Column("parent_version_id", "Utf8"),
        Column("source", "Utf8"),
        Column("geometry", "Json"),
        Column("sample_no", "Utf8"),
        Column("assembly_state", "Utf8"),
        Column("change_note", "Utf8"),
        Column("s2p_path", "Utf8"),
        Column("label", "Utf8"),
        Column("note", "Utf8"),
        Column("s2p_filename", "Utf8"),
        Column("created_at", "Timestamp"),
    ),
    primary_key=("id",),
    indexes=(Index("idx_version_object_id", ("object_id",)),),
)

DATA_TYPE = Table(
    name="data_type",
    comment="Тип данных: код, единицы, форма и JSON-схема результата.",
    columns=(
        Column("code", "Utf8", not_null=True),
        Column("title", "Utf8"),
        Column("units", "Utf8"),
        Column("shape", "Utf8"),
        Column("json_schema", "Json"),
    ),
    primary_key=("code",),
)

MODULE = Table(
    name="module",
    comment="Модуль: слой (базовый/надстройка) и типы входов и выходов.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("name", "Utf8"),
        Column("layer", "Utf8"),
        Column("input_types", "Json"),
        Column("output_types", "Json"),
    ),
    primary_key=("id",),
)

MODEL = Table(
    name="model",
    comment="Модель: версия, веса, рецепт, паспорт, метрики и статус.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("module_id", "Utf8", not_null=True),
        Column("version", "Utf8"),
        Column("parent_model_id", "Utf8"),
        Column("weights_path", "Utf8"),
        Column("recipe", "Json"),
        Column("passport", "Json"),
        Column("metrics", "Json"),
        Column("status", "Utf8"),
    ),
    primary_key=("id",),
    indexes=(Index("idx_model_module_id", ("module_id",)),),
)

DATASET = Table(
    name="dataset",
    comment="Обучающий набор: источники, размер, диапазоны параметров и seed.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("model_id", "Utf8", not_null=True),
        Column("sources", "Json"),
        Column("size", "Uint64"),
        Column("param_ranges", "Json"),
        Column("seed", "Uint64"),
    ),
    primary_key=("id",),
    indexes=(Index("idx_dataset_model_id", ("model_id",)),),
)

RUN = Table(
    name="run",
    comment="Запуск: версия, модель, конфиг, статус и уровень доверия.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("version_id", "Utf8", not_null=True),
        Column("model_id", "Utf8"),
        Column("parent_run_id", "Utf8"),
        Column("expect", "Utf8"),
        Column("attempt_key", "Utf8"),
        Column("config", "Json"),
        Column("status", "Utf8"),
        Column("trust", "Utf8"),
        Column("trust_reason", "Utf8"),
        Column("duration_ms", "Uint64"),
        Column("error_text", "Utf8"),
        Column("analysis_path", "Utf8"),
        Column("ml_result", "Json"),
        Column("created_at", "Timestamp"),
    ),
    primary_key=("id",),
    indexes=(
        Index("idx_run_version_id", ("version_id",)),
        Index("idx_run_model_id", ("model_id",)),
    ),
)

RESULT = Table(
    name="result",
    comment="Результат запуска: тип данных, путь, метрики и признак устаревания.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("run_id", "Utf8", not_null=True),
        Column("data_type", "Utf8"),
        Column("path", "Utf8"),
        Column("metrics", "Json"),
        Column("is_stale", "Bool"),
    ),
    primary_key=("id",),
    indexes=(Index("idx_result_run_id", ("run_id",)),),
)

CHECK = Table(
    name="check",
    comment="Проверка запуска: вид, значение, порог, результат и детали.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("run_id", "Utf8", not_null=True),
        Column("kind", "Utf8"),
        Column("value", "Double"),
        Column("threshold", "Double"),
        Column("passed", "Bool"),
        Column("details", "Json"),
    ),
    primary_key=("id",),
    indexes=(Index("idx_check_run_id", ("run_id",)),),
    # «check» — ключевое слово YQL, имя таблицы экранируется обратными кавычками.
    quoted=True,
)

DECISION = Table(
    name="decision",
    comment="Решение по версии: кто предложил, действие, обоснование и исход.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("version_id", "Utf8", not_null=True),
        Column("run_id", "Utf8"),
        Column("proposed_by", "Utf8"),
        Column("action", "Utf8"),
        Column("params", "Json"),
        Column("explanation", "Utf8"),
        Column("based_on", "Json"),
        Column("outcome", "Utf8"),
        Column("decided_by", "Utf8"),
        Column("decided_at", "Timestamp"),
    ),
    primary_key=("id",),
    indexes=(Index("idx_decision_version_id", ("version_id",)),),
)

JOURNAL = Table(
    name="journal",
    comment="Журнал платформы: события объектов, версий, расчётов и решений.",
    columns=(
        Column("id", "Utf8", not_null=True),
        Column("created_at", "Timestamp"),
        Column("kind", "Utf8"),
        Column("title", "Utf8"),
        Column("description", "Utf8"),
        Column("object_id", "Utf8"),
        Column("object_name", "Utf8"),
        Column("version_id", "Utf8"),
        Column("version_label", "Utf8"),
        Column("run_id", "Utf8"),
        Column("trust", "Utf8"),
        Column("actor", "Utf8"),
    ),
    primary_key=("id",),
    indexes=(Index("idx_journal_object_id", ("object_id",)),),
)


AGENT_SESSION = Table(
    name="agent_session",
    comment="Состояние агента по версии: шаг, предложение и решения.",
    columns=(
        Column("version_id", "Utf8", not_null=True),
        Column("session", "Json"),
        Column("updated_at", "Timestamp"),
    ),
    primary_key=("version_id",),
)


TABLES: tuple[Table, ...] = (
    OBJECT,
    REQUIREMENT,
    VERSION,
    DATA_TYPE,
    MODULE,
    MODEL,
    DATASET,
    RUN,
    RESULT,
    CHECK,
    DECISION,
    JOURNAL,
    AGENT_SESSION,
)


def create_statements() -> list[str]:
    """DDL-запросы для создания всех таблиц схемы."""
    return [table.ddl() for table in TABLES]
