"""Локальное хранилище платформы: JSON-индекс, файлы .s2p и результаты.

В MVP данные лежат в каталоге ``storage/`` (см. настройку ``CASE02_STORAGE_DIR``):
``platform.json`` — объекты, версии и запуски; ``s2p/`` — загруженные файлы;
``results/`` — JSON статичного расчёта. Записи только добавляются: история
версий и запусков не перезаписывается.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from app.storage.base import SOURCE_NOTES, StoreError, now_iso

logger = logging.getLogger(__name__)


def _now() -> str:
    return now_iso()


class LocalStore:
    """Хранилище объектов, версий и запусков с атомарной записью индекса."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.index_path = self.root / "platform.json"
        self.s2p_dir = self.root / "s2p"
        self.results_dir = self.root / "results"
        for directory in (self.root, self.s2p_dir, self.results_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._load()
        #: Отпечаток platform.json, по которому загружена копия в памяти.
        self._stamp = self._file_stamp()

    # --- служебные операции -------------------------------------------------

    def _load(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {
                "objects": {},
                "versions": {},
                "runs": {},
                "decisions": {},
                "agent_sessions": {},
                "journal": [],
            }
        try:
            loaded = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StoreError(f"Не удалось прочитать {self.index_path}: {exc}") from exc
        for section in ("objects", "versions", "runs", "decisions", "agent_sessions"):
            loaded.setdefault(section, {})
        loaded.setdefault("journal", [])
        return loaded

    def _file_stamp(self) -> tuple[int, int] | None:
        """Отпечаток индексного файла: время изменения и размер."""
        try:
            stat = self.index_path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _refresh(self) -> None:
        """Перечитать индекс, если его перезаписал другой процесс.

        Каждый экземпляр API держит свою копию индекса в памяти. Локально часто
        запускают несколько серверов (например, на 8000 и 8001), поэтому перед
        чтением и записью сверяем отпечаток файла: иначе сервер, стартовавший до
        создания объекта, отвечал бы 404 на объекты и версии другого экземпляра.
        """
        stamp = self._file_stamp()
        if stamp is None or stamp == self._stamp:
            return
        self._data = self._load()
        self._stamp = stamp

    def _save(self) -> None:
        temporary = self.index_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, self.index_path)
        self._stamp = self._file_stamp()

    def _write_json(self, path: Path, payload: Any) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)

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
            "created_at": _now(),
        }
        with self._lock:
            self._refresh()
            self._data["objects"][record["id"]] = record
            self._save()
        return record

    def get_object(self, object_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._refresh()
            return self._data["objects"].get(object_id)

    def list_objects(self) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh()
            objects = list(self._data["objects"].values())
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
        directory = self.s2p_dir / object_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{version_id}.s2p"
        path.write_bytes(s2p_content)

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
            "s2p_path": str(path.relative_to(self.root)),
            "s2p_filename": s2p_filename,
            "created_at": _now(),
        }
        with self._lock:
            self._refresh()
            self._data["versions"][version_id] = record
            self._save()
        return record

    def get_version(self, version_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._refresh()
            return self._data["versions"].get(version_id)

    def list_versions(self, object_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh()
            versions = [
                version
                for version in self._data["versions"].values()
                if version["object_id"] == object_id
            ]
        return sorted(versions, key=lambda item: item["created_at"])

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
        analysis_path: str | None = None
        if analysis is not None:
            path = self.results_dir / f"{run_id}.json"
            self._write_json(path, analysis)
            analysis_path = str(path.relative_to(self.root))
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
            "created_at": _now(),
        }
        with self._lock:
            self._refresh()
            self._data["runs"][run_id] = record
            self._save()
        return record

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._refresh()
            return self._data["runs"].get(run_id)

    def latest_run(self, version_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._refresh()
            runs = [
                run for run in self._data["runs"].values() if run["version_id"] == version_id
            ]
        if not runs:
            return None
        return max(runs, key=lambda item: item["created_at"])

    def read_analysis(self, run: dict[str, Any] | None) -> dict[str, Any] | None:
        """Прочитать сохранённый JSON расчёта для запуска."""
        if run is None or not run.get("analysis_path"):
            return None
        path = self.root / run["analysis_path"]
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Не удалось прочитать результат %s", path, exc_info=True)
            return None

    def read_s2p_path(self, version: dict[str, Any]) -> Path:
        """Путь к исходному файлу версии."""
        return self.root / version["s2p_path"]

    def read_s2p(self, version: dict[str, Any]) -> bytes:
        """Содержимое файла .s2p без привязки к тому, где он физически лежит."""
        return self.read_s2p_path(version).read_bytes()

    def list_runs(self, version_id: str) -> list[dict[str, Any]]:
        """Все запуски версии в порядке выполнения."""
        with self._lock:
            self._refresh()
            runs = [
                run for run in self._data["runs"].values() if run["version_id"] == version_id
            ]
        return sorted(runs, key=lambda item: item["created_at"])

    # --- сессии агента ------------------------------------------------------

    def agent_session(self, version_id: str) -> dict[str, Any] | None:
        """Сохранённое состояние агента по версии: шаги, предложение, решения."""
        with self._lock:
            self._refresh()
            session = self._data["agent_sessions"].get(version_id)
        return json.loads(json.dumps(session)) if session else None

    def save_agent_session(
        self,
        version_id: str,
        session: dict[str, Any],
        *,
        decision: dict[str, Any] | None = None,
    ) -> None:
        """Перезаписать состояние агента; решение агента дописать в ``decisions``."""
        stored = json.loads(json.dumps(session))
        with self._lock:
            self._refresh()
            self._data["agent_sessions"][version_id] = stored
            if decision is not None:
                self._upsert_agent_decision(version_id, decision)
            self._save()

    def _upsert_agent_decision(self, version_id: str, decision: dict[str, Any]) -> None:
        """Решение агента по ``id``: новое — создать, существующее — дополнить."""
        rows = self._data["decisions"]
        old = rows.get(decision["id"], {})
        rows[decision["id"]] = {
            **old,
            **decision,
            "version_id": version_id,
            "actor": old.get("actor") or ("rule" if decision.get("fallback") else "agent"),
            "created_at": old.get("created_at") or _now(),
        }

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
        """Добавить событие в журнал. Записи только добавляются, порядок сохраняется."""
        entry = {
            "id": f"evt-{uuid.uuid4().hex[:10]}",
            "created_at": _now(),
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
        with self._lock:
            self._refresh()
            self._data["journal"].append(entry)
            self._save()
        return entry

    def list_journal(
        self, object_id: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        """История действий: новые события первыми, при равном времени — обратный порядок."""
        with self._lock:
            self._refresh()
            entries = list(self._data["journal"])
        if object_id:
            entries = [entry for entry in entries if entry.get("object_id") == object_id]
        return list(reversed(entries))[:limit]

    def create_decision(
        self,
        version_id: str,
        *,
        action: str,
        comment: str | None,
        based_on: str | None,
    ) -> dict[str, Any]:
        """Сохранить решение инженера по версии (например, допуск к сборке)."""
        record = {
            "id": f"dec-{uuid.uuid4().hex[:10]}",
            "version_id": version_id,
            "action": action,
            "comment": comment,
            "based_on": based_on,
            "actor": "engineer",
            "created_at": _now(),
        }
        with self._lock:
            self._refresh()
            self._data["decisions"][record["id"]] = record
            self._save()
        return record

    def list_decisions(self, version_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh()
            decisions = [
                decision
                for decision in self._data["decisions"].values()
                if decision["version_id"] == version_id
            ]
        return sorted(decisions, key=lambda item: item["created_at"])

