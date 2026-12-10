"""Общий контракт хранилища платформы.

HTTP API не зависит от способа хранения: ``LocalStore`` пишет JSON и файлы на
диск, ``YdbStore`` — строки в YDB и файлы в Object Storage. Оба класса
реализуют протокол ``PlatformStore``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

SOURCE_NOTES = {
    "cst": "РАСЧЁТ CST",
    "bench": "ЗАМЕР НА СТЕНДЕ",
    "synthetic": "СИНТЕТИКА",
}


class StoreError(RuntimeError):
    """Хранилище недоступно или повреждено."""


def now_iso() -> str:
    """Текущее время UTC в формате, который отдаёт API."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@runtime_checkable
class PlatformStore(Protocol):
    """Операции хранилища, которые используют маршруты и представления API."""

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
    ) -> dict[str, Any]: ...

    def get_object(self, object_id: str) -> dict[str, Any] | None: ...

    def list_objects(self) -> list[dict[str, Any]]: ...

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
    ) -> dict[str, Any]: ...

    def get_version(self, version_id: str) -> dict[str, Any] | None: ...

    def list_versions(self, object_id: str) -> list[dict[str, Any]]: ...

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
    ) -> dict[str, Any]: ...

    def latest_run(self, version_id: str) -> dict[str, Any] | None: ...

    def read_analysis(
        self, run: dict[str, Any] | None
    ) -> dict[str, Any] | None: ...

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
    ) -> dict[str, Any]: ...

    def list_journal(
        self, object_id: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]: ...

    def create_decision(
        self,
        version_id: str,
        *,
        action: str,
        comment: str | None,
        based_on: str | None,
    ) -> dict[str, Any]: ...

    def list_decisions(self, version_id: str) -> list[dict[str, Any]]: ...

    def list_runs(self, version_id: str) -> list[dict[str, Any]]: ...

    def read_s2p(self, version: dict[str, Any]) -> bytes: ...

    def agent_session(self, version_id: str) -> dict[str, Any] | None: ...

    def save_agent_session(
        self,
        version_id: str,
        session: dict[str, Any],
        *,
        decision: dict[str, Any] | None = None,
    ) -> None: ...
