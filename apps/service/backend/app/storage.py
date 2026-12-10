"""Локальное файловое хранилище объектов, запусков и результатов."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4


def _record(prefix: str, **fields: Any) -> dict[str, Any]:
    return {"id": f"{prefix}-{uuid4().hex}", "created_at": datetime.now(UTC).isoformat(), **fields}


class LocalStore:
    """Хранение для одного процесса API; файловый индекс переживает перезапуск."""

    def __init__(self, directory: str | Path) -> None:
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "platform.json"
        self.lock = RLock()
        self.data = (
            json.loads(self.index.read_text(encoding="utf-8"))
            if self.index.exists()
            else {"objects": [], "versions": [], "runs": [], "decisions": [], "journal": []}
        )
        self.data.setdefault("agent_sessions", [])

    def _save(self) -> None:
        temp = self.index.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        os.replace(temp, self.index)

    def _append(self, collection: str, record: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.data[collection].append(record)
            self._save()
        return record

    def list_objects(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.data["objects"])

    def get_object(self, object_id: str) -> dict[str, Any] | None:
        return next((row for row in self.list_objects() if row["id"] == object_id), None)

    def create_object(self, **fields: Any) -> dict[str, Any]:
        return self._append("objects", _record("obj", **fields))

    def list_versions(self, object_id: str) -> list[dict[str, Any]]:
        with self.lock:
            return [row for row in self.data["versions"] if row["object_id"] == object_id]

    def get_version(self, version_id: str) -> dict[str, Any] | None:
        with self.lock:
            return next((row for row in self.data["versions"] if row["id"] == version_id), None)

    def create_version(
        self, object_id: str, *, s2p_content: bytes, **fields: Any
    ) -> dict[str, Any]:
        notes = {
            "bench": "ЗАМЕР НА СТЕНДЕ",
            "cst": "РАСЧЁТ CST",
            "synthetic": "СИНТЕТИЧЕСКИЕ ДАННЫЕ",
        }
        with self.lock:
            number = len(self.list_versions(object_id)) + 1
            record = _record(
                "ver",
                object_id=object_id,
                label=f"Версия {number}",
                note=notes[fields["source"]],
                **fields,
            )
            path = self.root / "s2p" / object_id / f"{record['id']}.s2p"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(s2p_content)
            record["s2p_path"] = str(path.relative_to(self.root))
            return self._append("versions", record)

    def create_run(
        self, version_id: str, *, analysis: dict[str, Any] | None, **fields: Any
    ) -> dict[str, Any]:
        with self.lock:
            record = _record("run", version_id=version_id, **fields)
            if analysis is not None:
                path = self.root / "results" / f"{record['id']}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(analysis, ensure_ascii=False, allow_nan=False), encoding="utf-8"
                )
                record["analysis_path"] = str(path.relative_to(self.root))
            return self._append("runs", record)

    def latest_run(self, version_id: str) -> dict[str, Any] | None:
        with self.lock:
            return next(
                (row for row in reversed(self.data["runs"]) if row["version_id"] == version_id),
                None,
            )

    def list_runs(self, version_id: str) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(row) for row in self.data["runs"] if row["version_id"] == version_id]

    def agent_session(self, version_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = next(
                (r for r in self.data["agent_sessions"] if r["version_id"] == version_id), None
            )
            return json.loads(json.dumps(row)) if row else None

    def save_agent_session(
        self, version_id: str, session: dict[str, Any], *, decision: dict[str, Any] | None = None
    ) -> None:
        with self.lock:
            self.data["agent_sessions"] = [
                r for r in self.data["agent_sessions"] if r["version_id"] != version_id
            ]
            self.data["agent_sessions"].append(json.loads(json.dumps(session, allow_nan=False)))
            if decision is not None:
                self._put_agent_decision(version_id, decision)
            self._save()

    def _put_agent_decision(self, version_id: str, decision: dict[str, Any]) -> None:
        rows = self.data["decisions"]
        index = next((i for i, row in enumerate(rows) if row["id"] == decision["id"]), None)
        old = rows[index] if index is not None else {}
        record = {
            **old,
            **decision,
            "version_id": version_id,
            "proposed_by": "rule" if decision.get("fallback") else "agent",
            "created_at": old.get("created_at") or datetime.now(UTC).isoformat(),
        }
        if index is None:
            rows.append(record)
        else:
            rows[index] = record

    def read_analysis(self, run: dict[str, Any] | None) -> dict[str, Any] | None:
        if run is None or not run.get("analysis_path"):
            return None
        return json.loads((self.root / run["analysis_path"]).read_text(encoding="utf-8"))

    def create_decision(self, version_id: str, **fields: Any) -> dict[str, Any]:
        return self._append(
            "decisions", _record("decision", version_id=version_id, actor="engineer", **fields)
        )

    def add_journal_entry(self, **fields: Any) -> dict[str, Any]:
        return self._append("journal", _record("event", **fields))

    def list_journal(
        self, *, object_id: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        with self.lock:
            return [
                row
                for row in reversed(self.data["journal"])
                if object_id is None or row.get("object_id") == object_id
            ][:limit]


PlatformStore = LocalStore


class StoreError(RuntimeError):
    """Хранилище не может быть создано с заданными настройками."""


def create_store(settings: Any, ydb_connection: Any) -> PlatformStore:
    if settings.storage_backend == "local":
        return LocalStore(settings.storage_dir)
    raise StoreError("YDB-хранилище недоступно: его реализация отсутствует в текущем main")
