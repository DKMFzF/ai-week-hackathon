"""Хранилище платформы в YDB: объекты, версии, запуски, журнал и решения.

Файлы (``.s2p`` и JSON расчёта) вынесены в Object Storage через
``FileStorage``; в YDB остаются строки и ключи объектов бакета.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import ydb

from app.clients.ydb import YdbConnection
from app.storage.base import SOURCE_NOTES, StoreError, now_iso
from app.storage.files import FileStorage

logger = logging.getLogger(__name__)

#: Подстановка для строк, созданных до появления колонки created_at.
DEFAULT_CREATED_AT = "1970-01-01T00:00:00.000+00:00"


def iso_timestamp(value: Any) -> str | None:
    """Привести Timestamp YDB (микросекунды или datetime) к ISO-8601."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat(timespec="milliseconds")
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1_000_000, UTC).isoformat(
            timespec="milliseconds"
        )
    if isinstance(value, str):
        return value
    return None


def ydb_timestamp(iso: str) -> datetime:
    """ISO-8601 → datetime для параметра типа Timestamp."""
    return datetime.fromisoformat(iso)


def json_value(value: Any) -> Any:
    """Прочитать колонку Json: YDB отдаёт её строкой."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def object_record(data: dict[str, Any]) -> dict[str, Any]:
    """Строка таблицы object → запись, с которой работает API."""
    return {
        "id": data["id"],
        "name": data["name"],
        "topology": json_value(data.get("topology")) or [],
        "n_resonators": int(data.get("n_resonators") or 0),
        "f0_hz": float(data.get("f0_hz") or 0.0),
        "bw_hz": float(data.get("bw_hz") or 0.0),
        "target_m": json_value(data.get("target_m")),
        "parent_assembly_id": data.get("parent_assembly_id"),
        "channel_no": data.get("channel_no"),
        "created_at": iso_timestamp(data.get("created_at")) or DEFAULT_CREATED_AT,
    }


def version_record(
    data: dict[str, Any], fallback_label: str = "Версия"
) -> dict[str, Any]:
    """Строка таблицы version → запись, с которой работает API."""
    source = data.get("source")
    return {
        "id": data["id"],
        "object_id": data["object_id"],
        "parent_version_id": data.get("parent_version_id"),
        "label": data.get("label") or fallback_label,
        "note": data.get("note")
        or SOURCE_NOTES.get(source or "", (source or "—").upper()),
        "source": source,
        "sample_no": data.get("sample_no"),
        "assembly_state": data.get("assembly_state"),
        "change_note": data.get("change_note"),
        "s2p_path": data.get("s2p_path"),
        "s2p_filename": data.get("s2p_filename"),
        "created_at": iso_timestamp(data.get("created_at")) or DEFAULT_CREATED_AT,
    }


def run_record(data: dict[str, Any]) -> dict[str, Any]:
    """Строка таблицы run → запись запуска."""
    return {
        "id": data["id"],
        "version_id": data["version_id"],
        "model": data.get("model_id") or "",
        "status": data.get("status") or "done",
        "trust": data.get("trust"),
        "trust_reason": data.get("trust_reason"),
        "duration_ms": data.get("duration_ms"),
        "error_text": data.get("error_text"),
        "analysis_path": data.get("analysis_path"),
        "parent_run_id": data.get("parent_run_id"),
        "expect": data.get("expect"),
        "attempt_key": data.get("attempt_key"),
        "ml_result": json_value(data.get("ml_result")),
        "created_at": iso_timestamp(data.get("created_at")) or DEFAULT_CREATED_AT,
    }


def journal_record(data: dict[str, Any]) -> dict[str, Any]:
    """Строка таблицы journal → запись события."""
    return {
        "id": data["id"],
        "created_at": iso_timestamp(data.get("created_at")) or DEFAULT_CREATED_AT,
        "kind": data.get("kind") or "object.created",
        "title": data.get("title") or "",
        "description": data.get("description"),
        "object_id": data.get("object_id"),
        "object_name": data.get("object_name"),
        "version_id": data.get("version_id"),
        "version_label": data.get("version_label"),
        "run_id": data.get("run_id"),
        "trust": data.get("trust"),
        "actor": data.get("actor") or "engineer",
    }


def decision_record(data: dict[str, Any]) -> dict[str, Any]:
    """Строка таблицы decision → запись решения."""
    return {
        "id": data["id"],
        "version_id": data["version_id"],
        "run_id": data.get("run_id"),
        "action": data.get("action") or "",
        "params": json_value(data.get("params")) or {},
        "comment": data.get("explanation"),
        "based_on": data.get("based_on"),
        "outcome": data.get("outcome"),
        "decided_by": data.get("decided_by"),
        "actor": data.get("proposed_by") or "engineer",
        "created_at": iso_timestamp(data.get("decided_at")) or DEFAULT_CREATED_AT,
    }


def journal_id(stamp: datetime) -> str:
    """Идентификатор события: сортируется по времени создания."""
    micros = int(stamp.timestamp() * 1_000_000)
    return f"evt-{micros:016d}-{uuid.uuid4().hex[:6]}"


class YdbStore:
    """Хранилище платформы: строки в YDB, файлы — в Object Storage."""

    def __init__(
        self, connection: YdbConnection, files: FileStorage, *, timeout: float = 5.0
    ) -> None:
        self._connection = connection
        self._files = files
        self._timeout = timeout

    # --- служебные операции -------------------------------------------------

    def _execute(
        self, query: str, params: dict[str, tuple[Any, str]] | None = None
    ) -> list[Any]:
        """Выполнить YQL с типизированными параметрами."""
        declares: list[str] = []
        values: dict[str, Any] = {}
        for name, (value, type_name) in (params or {}).items():
            declares.append(f"DECLARE ${name} AS {type_name};")
            values[f"${name}"] = value
        sql = "\n".join([*declares, query]) if declares else query

        session = self._connection.pool.acquire(timeout=self._timeout)
        request_settings = ydb.BaseRequestSettings().with_timeout(self._timeout)
        try:
            prepared = session.prepare(sql, settings=request_settings)
            return session.transaction().execute(
                prepared,
                values,
                commit_tx=True,
                settings=request_settings,
            )
        except Exception as exc:
            raise StoreError(f"Ошибка YDB: {exc}") from exc
        finally:
            self._connection.pool.release(session)

    def _fetch(
        self, query: str, params: dict[str, tuple[Any, str]] | None = None
    ) -> list[dict[str, Any]]:
        """Выполнить SELECT и вернуть строки как обычные словари."""
        result_sets = self._execute(query, params)
        if not result_sets:
            return []
        return [dict(row.items()) for row in result_sets[0].rows]

    # --- объекты ------------------------------------------------------------

    def create_object(
        self,
        *,
        name: str,
        n_resonators: int,
        f0_hz: float,
        bw_hz: float,
        topology: list[list[int]],
        channel_no: int | None = None,
        parent_assembly_id: str | None = None,
    ) -> dict[str, Any]:
        record = {
            "id": f"obj-{uuid.uuid4().hex[:10]}",
            "name": name,
            "n_resonators": n_resonators,
            "f0_hz": f0_hz,
            "bw_hz": bw_hz,
            "topology": topology,
            "target_m": None,
            "channel_no": channel_no,
            "parent_assembly_id": parent_assembly_id,
            "created_at": now_iso(),
        }
        self._execute(
            """
            UPSERT INTO object
                (id, name, topology, n_resonators, f0_hz, bw_hz, target_m,
                 parent_assembly_id, channel_no, created_at)
            VALUES
                ($id, $name, $topology, $n_resonators, $f0_hz, $bw_hz, $target_m,
                 $parent_assembly_id, $channel_no, $created_at);
            """,
            {
                "id": (record["id"], "Utf8"),
                "name": (record["name"], "Utf8"),
                "topology": (json.dumps(topology, ensure_ascii=False), "Json"),
                "n_resonators": (n_resonators, "Uint32"),
                "f0_hz": (f0_hz, "Double"),
                "bw_hz": (bw_hz, "Double"),
                "target_m": (None, "Optional<Json>"),
                "parent_assembly_id": (parent_assembly_id, "Optional<Utf8>"),
                "channel_no": (channel_no, "Optional<Uint32>"),
                "created_at": (ydb_timestamp(record["created_at"]), "Timestamp"),
            },
        )
        return record

    def get_object(self, object_id: str) -> dict[str, Any] | None:
        rows = self._fetch(
            "SELECT * FROM object WHERE id = $id;", {"id": (object_id, "Utf8")}
        )
        return object_record(rows[0]) if rows else None

    def list_objects(self) -> list[dict[str, Any]]:
        objects = [object_record(row) for row in self._fetch("SELECT * FROM object;")]
        return sorted(objects, key=lambda item: item["created_at"], reverse=True)

    # --- версии -------------------------------------------------------------

    def create_version(
        self,
        object_id: str,
        *,
        source: str,
        sample_no: str | None,
        assembly_state: str,
        change_note: str,
        s2p_filename: str,
        s2p_content: bytes,
    ) -> dict[str, Any]:
        versions = self.list_versions(object_id)
        version_id = f"ver-{uuid.uuid4().hex[:10]}"
        s2p_path = self._files.put_s2p(object_id, version_id, s2p_content)
        record = {
            "id": version_id,
            "object_id": object_id,
            "parent_version_id": versions[-1]["id"] if versions else None,
            "label": f"Версия {len(versions) + 1}",
            "note": SOURCE_NOTES.get(source, source.upper()),
            "source": source,
            "sample_no": sample_no,
            "assembly_state": assembly_state,
            "change_note": change_note,
            "s2p_path": s2p_path,
            "s2p_filename": s2p_filename,
            "created_at": now_iso(),
        }
        self._execute(
            """
            UPSERT INTO version
                (id, object_id, parent_version_id, source, geometry, sample_no,
                 assembly_state, change_note, s2p_path, label, note, s2p_filename,
                 created_at)
            VALUES
                ($id, $object_id, $parent_version_id, $source, $geometry, $sample_no,
                 $assembly_state, $change_note, $s2p_path, $label, $note,
                 $s2p_filename, $created_at);
            """,
            {
                "id": (record["id"], "Utf8"),
                "object_id": (object_id, "Utf8"),
                "parent_version_id": (record["parent_version_id"], "Optional<Utf8>"),
                "source": (source, "Utf8"),
                "geometry": (None, "Optional<Json>"),
                "sample_no": (sample_no, "Optional<Utf8>"),
                "assembly_state": (assembly_state, "Utf8"),
                "change_note": (change_note, "Utf8"),
                "s2p_path": (s2p_path, "Utf8"),
                "label": (record["label"], "Utf8"),
                "note": (record["note"], "Utf8"),
                "s2p_filename": (s2p_filename, "Utf8"),
                "created_at": (ydb_timestamp(record["created_at"]), "Timestamp"),
            },
        )
        return record

    def get_version(self, version_id: str) -> dict[str, Any] | None:
        rows = self._fetch(
            "SELECT * FROM version WHERE id = $id;", {"id": (version_id, "Utf8")}
        )
        if not rows:
            return None
        siblings = self.list_versions(rows[0]["object_id"])
        index = next(
            (
                position
                for position, version in enumerate(siblings, start=1)
                if version["id"] == version_id
            ),
            1,
        )
        return version_record(rows[0], f"Версия {index}")

    def list_versions(self, object_id: str) -> list[dict[str, Any]]:
        rows = self._fetch(
            "SELECT * FROM version WHERE object_id = $oid;",
            {"oid": (object_id, "Utf8")},
        )
        rows.sort(key=lambda row: iso_timestamp(row.get("created_at")) or "")
        return [
            version_record(row, f"Версия {index}")
            for index, row in enumerate(rows, start=1)
        ]

    # --- запуски и результаты ----------------------------------------------

    def create_run(
        self,
        version_id: str,
        *,
        status: str,
        trust: str | None,
        model: str,
        analysis: dict[str, Any] | None,
        trust_reason: str | None = None,
        duration_ms: int | None = None,
        error_text: str | None = None,
        parent_run_id: str | None = None,
        expect: str | None = None,
        attempt_key: str | None = None,
        ml_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        run_id = f"run-{uuid.uuid4().hex[:10]}"
        analysis_path = (
            self._files.put_analysis(run_id, analysis) if analysis is not None else None
        )
        record = {
            "id": run_id,
            "version_id": version_id,
            "model": model,
            "status": status,
            "trust": trust,
            "trust_reason": trust_reason,
            "duration_ms": duration_ms,
            "error_text": error_text,
            "analysis_path": analysis_path,
            "parent_run_id": parent_run_id,
            "expect": expect,
            "attempt_key": attempt_key,
            "ml_result": ml_result,
            "created_at": now_iso(),
        }
        self._execute(
            """
            UPSERT INTO run
                (id, version_id, model_id, status, trust, trust_reason,
                 duration_ms, error_text, analysis_path, parent_run_id, expect,
                 attempt_key, ml_result, created_at)
            VALUES
                ($id, $version_id, $model_id, $status, $trust, $trust_reason,
                 $duration_ms, $error_text, $analysis_path, $parent_run_id, $expect,
                 $attempt_key, $ml_result, $created_at);
            """,
            {
                "id": (run_id, "Utf8"),
                "version_id": (version_id, "Utf8"),
                "model_id": (model, "Utf8"),
                "status": (status, "Utf8"),
                "trust": (trust, "Optional<Utf8>"),
                "trust_reason": (trust_reason, "Optional<Utf8>"),
                "duration_ms": (duration_ms, "Optional<Uint64>"),
                "error_text": (error_text, "Optional<Utf8>"),
                "analysis_path": (analysis_path, "Optional<Utf8>"),
                "parent_run_id": (parent_run_id, "Optional<Utf8>"),
                "expect": (expect, "Optional<Utf8>"),
                "attempt_key": (attempt_key, "Optional<Utf8>"),
                "ml_result": (
                    json.dumps(ml_result, ensure_ascii=False)
                    if ml_result is not None
                    else None,
                    "Optional<Json>",
                ),
                "created_at": (ydb_timestamp(record["created_at"]), "Timestamp"),
            },
        )
        return record

    def latest_run(self, version_id: str) -> dict[str, Any] | None:
        rows = self._fetch(
            "SELECT * FROM run WHERE version_id = $vid;",
            {"vid": (version_id, "Utf8")},
        )
        if not rows:
            return None
        runs = [run_record(row) for row in rows]
        return max(runs, key=lambda item: item["created_at"])

    def list_runs(self, version_id: str) -> list[dict[str, Any]]:
        rows = self._fetch(
            "SELECT * FROM run WHERE version_id = $vid;",
            {"vid": (version_id, "Utf8")},
        )
        runs = [run_record(row) for row in rows]
        return sorted(runs, key=lambda item: item["created_at"])

    def read_analysis(self, run: dict[str, Any] | None) -> dict[str, Any] | None:
        if run is None:
            return None
        return self._files.read_analysis(run.get("analysis_path"))

    def read_s2p(self, version: dict[str, Any]) -> bytes:
        """Прочитать файл версии из Object Storage."""
        return self._files.read_s2p(version.get("s2p_path"))

    # --- журнал и решения ---------------------------------------------------

    def add_journal_entry(
        self,
        *,
        kind: str,
        title: str,
        description: str | None = None,
        object_id: str | None = None,
        object_name: str | None = None,
        version_id: str | None = None,
        version_label: str | None = None,
        run_id: str | None = None,
        trust: str | None = None,
    ) -> dict[str, Any]:
        stamp = datetime.now(UTC)
        entry = {
            "id": journal_id(stamp),
            "created_at": stamp.isoformat(timespec="milliseconds"),
            "kind": kind,
            "title": title,
            "description": description,
            "object_id": object_id,
            "object_name": object_name,
            "version_id": version_id,
            "version_label": version_label,
            "run_id": run_id,
            "trust": trust,
            "actor": "engineer",
        }
        self._execute(
            """
            UPSERT INTO journal
                (id, created_at, kind, title, description, object_id, object_name,
                 version_id, version_label, run_id, trust, actor)
            VALUES
                ($id, $created_at, $kind, $title, $description, $object_id,
                 $object_name, $version_id, $version_label, $run_id, $trust, $actor);
            """,
            {
                "id": (entry["id"], "Utf8"),
                "created_at": (stamp, "Timestamp"),
                "kind": (kind, "Utf8"),
                "title": (title, "Utf8"),
                "description": (description, "Optional<Utf8>"),
                "object_id": (object_id, "Optional<Utf8>"),
                "object_name": (object_name, "Optional<Utf8>"),
                "version_id": (version_id, "Optional<Utf8>"),
                "version_label": (version_label, "Optional<Utf8>"),
                "run_id": (run_id, "Optional<Utf8>"),
                "trust": (trust, "Optional<Utf8>"),
                "actor": (entry["actor"], "Utf8"),
            },
        )
        return entry

    def list_journal(
        self, object_id: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        if object_id:
            rows = self._fetch(
                "SELECT * FROM journal WHERE object_id = $oid "
                f"ORDER BY id DESC LIMIT {safe_limit};",
                {"oid": (object_id, "Utf8")},
            )
        else:
            rows = self._fetch(
                f"SELECT * FROM journal ORDER BY id DESC LIMIT {safe_limit};"
            )
        return [journal_record(row) for row in rows]

    def create_decision(
        self,
        version_id: str,
        *,
        action: str,
        comment: str | None,
        based_on: str | None,
    ) -> dict[str, Any]:
        record = {
            "id": f"dec-{uuid.uuid4().hex[:10]}",
            "version_id": version_id,
            "action": action,
            "comment": comment,
            "based_on": based_on,
            "actor": "engineer",
            "created_at": now_iso(),
        }
        self._execute(
            """
            UPSERT INTO decision
                (id, version_id, proposed_by, action, explanation, based_on,
                 decided_at)
            VALUES
                ($id, $version_id, $proposed_by, $action, $explanation, $based_on,
                 $decided_at);
            """,
            {
                "id": (record["id"], "Utf8"),
                "version_id": (version_id, "Utf8"),
                "proposed_by": (record["actor"], "Utf8"),
                "action": (action, "Utf8"),
                "explanation": (comment, "Optional<Utf8>"),
                "based_on": (based_on, "Optional<Utf8>"),
                "decided_at": (ydb_timestamp(record["created_at"]), "Timestamp"),
            },
        )
        return record

    def list_decisions(self, version_id: str) -> list[dict[str, Any]]:
        rows = self._fetch(
            "SELECT * FROM decision WHERE version_id = $vid;",
            {"vid": (version_id, "Utf8")},
        )
        decisions = [decision_record(row) for row in rows]
        return sorted(decisions, key=lambda item: item["created_at"])

    # --- сессии агента ------------------------------------------------------

    def agent_session(self, version_id: str) -> dict[str, Any] | None:
        """Сохранённое состояние агента по версии: шаги, предложение, решения."""
        rows = self._fetch(
            "SELECT session FROM agent_session WHERE version_id = $vid;",
            {"vid": (version_id, "Utf8")},
        )
        return json_value(rows[0].get("session")) if rows else None

    def save_agent_session(
        self,
        version_id: str,
        session: dict[str, Any],
        *,
        decision: dict[str, Any] | None = None,
    ) -> None:
        """Перезаписать состояние агента; решение агента дописать в ``decision``."""
        self._execute(
            """
            UPSERT INTO agent_session (version_id, session, updated_at)
            VALUES ($version_id, $session, $updated_at);
            """,
            {
                "version_id": (version_id, "Utf8"),
                "session": (json.dumps(session, ensure_ascii=False), "Json"),
                "updated_at": (datetime.now(UTC), "Timestamp"),
            },
        )
        if decision is not None:
            self._upsert_agent_decision(version_id, decision)

    def _upsert_agent_decision(self, version_id: str, decision: dict[str, Any]) -> None:
        """Решение агента по ``id``: новое — создать, существующее — дополнить."""
        decided_at = ydb_timestamp(decision.get("decided_at") or now_iso())
        self._execute(
            """
            UPSERT INTO decision
                (id, version_id, run_id, proposed_by, action, params, explanation,
                 based_on, outcome, decided_by, decided_at)
            VALUES
                ($id, $version_id, $run_id, $proposed_by, $action, $params, $explanation,
                 $based_on, $outcome, $decided_by, $decided_at);
            """,
            {
                "id": (decision["id"], "Utf8"),
                "version_id": (version_id, "Utf8"),
                "run_id": (decision.get("run_id"), "Optional<Utf8>"),
                "proposed_by": ("rule" if decision.get("fallback") else "agent", "Utf8"),
                "action": (decision.get("action"), "Optional<Utf8>"),
                "params": (
                    json.dumps(decision.get("params") or {}, ensure_ascii=False),
                    "Json",
                ),
                "explanation": (decision.get("comment"), "Optional<Utf8>"),
                "based_on": (decision.get("based_on"), "Optional<Utf8>"),
                "outcome": (decision.get("outcome"), "Optional<Utf8>"),
                "decided_by": (decision.get("decided_by"), "Optional<Utf8>"),
                "decided_at": (decided_at, "Timestamp"),
            },
        )
