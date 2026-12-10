"""Проверки YdbStore без облака: преобразование строк и выбор хранилища."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.core.config import Settings
from app.storage import LocalStore, PlatformStore, StoreError, create_store
from app.storage.files import S3FileStorage
from app.storage.ydb import (
    DEFAULT_CREATED_AT,
    decision_record,
    iso_timestamp,
    journal_id,
    journal_record,
    json_value,
    object_record,
    run_record,
    version_record,
    ydb_timestamp,
)


def test_iso_timestamp_reads_ydb_microseconds() -> None:
    stamp = datetime(2026, 1, 15, 10, 44, tzinfo=UTC)
    micros = int(stamp.timestamp() * 1_000_000)

    assert iso_timestamp(micros) == "2026-01-15T10:44:00.000+00:00"


def test_iso_timestamp_keeps_datetime() -> None:
    stamp = datetime(2026, 1, 15, 10, 44, tzinfo=UTC)

    assert iso_timestamp(stamp) == stamp.isoformat(timespec="milliseconds")


def test_timestamp_roundtrip() -> None:
    iso = "2026-12-10T11:00:00.123+00:00"

    assert iso_timestamp(ydb_timestamp(iso)) == iso


def test_json_value_parses_json_column() -> None:
    assert json_value(json.dumps([[1, 2]])) == [[1, 2]]
    assert json_value(b"[[3]]") == [[3]]


def test_json_value_handles_broken_json() -> None:
    assert json_value("{oops") is None
    assert json_value(None) is None


def test_object_record_fills_missing_created_at() -> None:
    record = object_record(
        {
            "id": "ku-12-channel-1",
            "name": "Ку-12 канал 1",
            "topology": json.dumps([[1, 2]]),
            "n_resonators": 12,
            "f0_hz": 12.73e9,
            "bw_hz": 36e6,
            "channel_no": 1,
        }
    )

    assert record["created_at"] == DEFAULT_CREATED_AT
    assert record["topology"] == [[1, 2]]
    assert record["n_resonators"] == 12


def test_version_record_falls_back_to_sequential_label() -> None:
    record = version_record(
        {"id": "v1", "object_id": "o1", "source": "cst"}, "Версия 2"
    )

    assert record["label"] == "Версия 2"
    assert record["note"] == "РАСЧЁТ CST"


def test_run_record_maps_model_id_and_timestamp() -> None:
    stamp = datetime(2026, 1, 15, 10, 44, tzinfo=UTC)
    record = run_record(
        {
            "id": "run-1",
            "version_id": "v1",
            "model_id": "static-mq",
            "status": "done",
            "created_at": int(stamp.timestamp() * 1_000_000),
        }
    )

    assert record["model"] == "static-mq"
    assert record["created_at"] == "2026-01-15T10:44:00.000+00:00"


def test_journal_record_defaults_actor_and_kind() -> None:
    record = journal_record({"id": "evt-1", "title": "Событие"})

    assert record["actor"] == "engineer"
    assert record["kind"] == "object.created"
    assert record["created_at"] == DEFAULT_CREATED_AT


def test_decision_record_maps_decision_columns() -> None:
    record = decision_record(
        {
            "id": "dec-1",
            "version_id": "v1",
            "action": "accept_for_assembly",
            "explanation": "допускаем",
            "proposed_by": "engineer",
            "decided_at": 0,
        }
    )

    assert record["comment"] == "допускаем"
    assert record["actor"] == "engineer"


def test_journal_id_sorts_by_time() -> None:
    earlier = journal_id(datetime(2026, 1, 15, 9, 0, tzinfo=UTC))
    later = journal_id(datetime(2026, 1, 15, 10, 0, tzinfo=UTC))

    assert earlier < later


def test_s3_keys_use_prefix() -> None:
    storage = S3FileStorage(
        bucket="leyska-service",
        endpoint="https://storage.yandexcloud.net",
        region="ru-central1",
        access_key="key",
        secret_key="secret",
        prefix="case02/",
    )

    assert storage._key("results/run-1.json") == "case02/results/run-1.json"


def test_local_store_satisfies_platform_protocol(tmp_path: Path) -> None:
    assert isinstance(LocalStore(tmp_path), PlatformStore)


def test_create_store_defaults_to_local(tmp_path: Path) -> None:
    settings = Settings(storage_dir=str(tmp_path))

    assert isinstance(create_store(settings, None), LocalStore)


def test_create_store_ydb_requires_connection(tmp_path: Path) -> None:
    settings = Settings(storage_backend="ydb", storage_dir=str(tmp_path))

    with pytest.raises(StoreError, match="подключение к YDB"):
        create_store(settings, None)
