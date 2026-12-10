"""Сборка ответов API из записей локального хранилища."""

from __future__ import annotations

from typing import Any

from app.schemas.objects import (
    AnalysisView,
    ObjectStatus,
    ObjectView,
    RunView,
    VersionSummary,
    VersionView,
)
from app.storage import PlatformStore


def format_summary(n_resonators: int, f0_hz: float, bw_hz: float) -> str:
    """Короткая подпись объекта для карточки: «12 резонаторов · f0 12,73 ГГц · полоса 36 МГц»."""
    f0 = f"{f0_hz / 1e9:.2f}".replace(".", ",")
    bw = f"{bw_hz / 1e6:.0f}"
    return f"{n_resonators} резонаторов · f0 {f0} ГГц · полоса {bw} МГц"


def _run_view(run: dict[str, Any] | None) -> RunView | None:
    if run is None:
        return None
    return RunView(
        id=run["id"],
        model=run["model"],
        status=run["status"],
        trust=run.get("trust"),
        trust_reason=run.get("trust_reason"),
        duration_ms=run.get("duration_ms"),
        error_text=run.get("error_text"),
        ml_result=run.get("ml_result"),
        created_at=run["created_at"],
    )


def version_status(
    store: PlatformStore, version: dict[str, Any]
) -> tuple[ObjectStatus, str | None]:
    """Статус версии по последнему запуску и его уровень доверия."""
    run = store.latest_run(version["id"])
    if run is None:
        return "draft", None
    if run["status"] == "running":
        return "running", None
    if run["status"] == "error":
        return "error", run.get("trust")
    return "ready", run.get("trust")


def version_summary(store: PlatformStore, version: dict[str, Any]) -> VersionSummary:
    status, trust = version_status(store, version)
    return VersionSummary(
        id=version["id"],
        label=version["label"],
        note=version["note"],
        source=version.get("source"),
        sample_no=version.get("sample_no"),
        assembly_state=version.get("assembly_state"),
        change_note=version.get("change_note"),
        s2p_filename=version.get("s2p_filename"),
        created_at=version["created_at"],
        status=status,
        trust=trust,
    )


def _confirmed(store: PlatformStore, versions: list[dict[str, Any]]) -> bool:
    """Последняя версия объекта допущена инженером к сборке."""
    if not versions:
        return False
    return any(
        decision.get("action") == "accept_for_assembly"
        and decision.get("actor") == "engineer"
        for decision in store.list_decisions(versions[-1]["id"])
    )


def object_view(store: PlatformStore, record: dict[str, Any]) -> ObjectView:
    """Ответ по объекту: паспорт, версии, статус и последнее доверие."""
    versions = store.list_versions(record["id"])
    summaries = [version_summary(store, version) for version in versions]
    statuses = [summary.status for summary in summaries]
    if not statuses:
        status: ObjectStatus = "draft"
    elif "running" in statuses:
        status = "running"
    elif statuses[-1] == "error":
        status = "error"
    else:
        status = "ready"
    return ObjectView(
        id=record["id"],
        name=record["name"],
        n_resonators=record["n_resonators"],
        f0_hz=record["f0_hz"],
        bw_hz=record["bw_hz"],
        channel_no=record.get("channel_no"),
        parent_assembly_id=record.get("parent_assembly_id"),
        topology=record.get("topology") or [],
        summary=format_summary(record["n_resonators"], record["f0_hz"], record["bw_hz"]),
        created_at=record["created_at"],
        status=status,
        last_trust=summaries[-1].trust if summaries else None,
        confirmed=_confirmed(store, versions),
        versions=summaries,
    )


def version_view(store: PlatformStore, version: dict[str, Any]) -> VersionView | None:
    """Полный ответ по версии: данные версии, запуск и результат расчёта."""
    record = store.get_object(version["object_id"])
    if record is None:
        return None
    run = store.latest_run(version["id"])
    analysis = store.read_analysis(run)
    return VersionView(
        id=version["id"],
        object_id=version["object_id"],
        label=version["label"],
        note=version["note"],
        source=version.get("source"),
        sample_no=version.get("sample_no"),
        assembly_state=version.get("assembly_state"),
        change_note=version.get("change_note"),
        s2p_filename=version.get("s2p_filename"),
        created_at=version["created_at"],
        object=object_view(store, record),
        run=_run_view(run),
        analysis=AnalysisView.model_validate(analysis) if analysis else None,
    )
