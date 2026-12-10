"""Маршруты версий: загрузка .s2p, проверка и статичный расчёт."""

from __future__ import annotations

import logging
from time import perf_counter
from typing import Annotated, Any, NoReturn

from fastapi import APIRouter, Depends, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from app.analysis import (
    STATIC_MODEL_ID,
    S2PData,
    S2PError,
    analyze,
    parse_s2p,
    validate_s2p,
)
from app.analysis.ml import (
    IncompatibleModel,
    MLIncompatibleModel,
    MLMethodError,
    analyze_ml,
    methods,
)
from app.analysis.static import SUPPORTED_RESONATORS
from app.api.routes.objects import StoreDep
from app.api.views import version_summary, version_view
from app.core.config import Settings, get_settings
from app.core.errors import ServiceError
from app.schemas.objects import (
    AssemblyState,
    DecisionCreate,
    DecisionView,
    Source,
    VersionSummary,
    VersionView,
)
from app.storage import PlatformStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["versions"])

TRUST_LABELS = {
    "green": "высокое",
    "yellow": "среднее",
    "red": "низкое",
    "unknown": "не определено",
}


def _reject_upload(
    store: PlatformStore,
    record: dict[str, Any],
    message: str,
    issues: list[str],
    *,
    status_code: int = 422,
) -> NoReturn:
    """Записать отклонённую загрузку в журнал и вернуть ошибку контракта."""
    store.add_journal_entry(
        kind="version.rejected",
        title=f"Загрузка .s2p отклонена · {record['name']}",
        description="; ".join(issues),
        object_id=record["id"],
        object_name=record["name"],
        trust="red",
    )
    raise ServiceError(
        status_code,
        "invalid_s2p" if status_code == 422 else "file_too_large",
        message,
        {"issues": issues},
    )


@router.post(
    "/objects/{object_id}/versions",
    response_model=VersionView,
    status_code=201,
    summary="Создать версию и запустить статичный расчёт",
)
async def create_version(
    object_id: str,
    store: StoreDep,
    settings: Annotated[Settings, Depends(get_settings)],
    source: Annotated[Source, Form()],
    change_note: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
    sample_no: Annotated[str | None, Form()] = None,
    assembly_state: Annotated[AssemblyState, Form()] = "standalone",
    method: Annotated[str, Form()] = STATIC_MODEL_ID,
) -> VersionView:
    """Принять .s2p, проверить файл и выполнить статичный расчёт M и Q.

    Файл сохраняется в хранилище до расчёта: даже при ошибке модуля версия и
    причина остановки остаются в истории. Неподдерживаемая топология не
    блокирует создание версии, но запуск завершается с причиной и красным
    уровнем доверия.
    """
    record = store.get_object(object_id)
    if record is None:
        raise ServiceError(404, "object_not_found", f"Объект {object_id} не найден")

    selected = next((item for item in methods(settings) if item["id"] == method), None)
    if selected is None or not selected["available"]:
        raise ServiceError(
            422, "invalid_method", selected["reason"] if selected else "Неизвестный метод"
        )

    note = change_note.strip()
    if not note:
        raise ServiceError(
            422,
            "validation_error",
            "Опишите, что изменили в версии",
            {"issues": ["поле «Что изменили» не может быть пустым"]},
        )

    filename = file.filename or "upload.s2p"
    if not filename.lower().endswith(".s2p"):
        _reject_upload(
            store,
            record,
            "Нужен файл с расширением .s2p",
            ["поддерживаются только файлы Touchstone .s2p"],
        )
    content = await file.read(settings.s2p_max_bytes + 1)
    if not content:
        _reject_upload(store, record, "Файл пуст", ["файл не содержит данных"])
    if len(content) > settings.s2p_max_bytes:
        _reject_upload(
            store,
            record,
            "Файл слишком большой",
            [f"допустимый размер — {settings.s2p_max_bytes // (1024 * 1024)} МБ"],
            status_code=413,
        )

    try:
        parsed = parse_s2p(content)
        validate_s2p(parsed, f0_hz=record["f0_hz"], bw_hz=record["bw_hz"])
    except S2PError as exc:
        _reject_upload(store, record, "Файл .s2p не прошёл проверку", exc.issues)

    version = store.create_version(
        object_id,
        source=source,
        sample_no=(sample_no or "").strip() or None,
        assembly_state=assembly_state,
        change_note=note,
        s2p_filename=filename,
        s2p_content=content,
    )
    store.add_journal_entry(
        kind="version.created",
        title=f"{version['label']} · {version['note']}",
        description=" · ".join(
            part
            for part in (
                f"образец {version['sample_no']}" if version.get("sample_no") else None,
                note,
                f"файл {filename}",
            )
            if part
        ),
        object_id=record["id"],
        object_name=record["name"],
        version_id=version["id"],
        version_label=version["label"],
    )

    if record["n_resonators"] != SUPPORTED_RESONATORS:
        error_text = (
            f"Выбранный метод поддерживает {SUPPORTED_RESONATORS} резонаторов, "
            f"у объекта {record['n_resonators']}"
        )
        store.create_run(
            version["id"],
            status="error",
            trust="red",
            trust_reason="топология не поддерживается выбранным методом",
            duration_ms=0,
            error_text=error_text,
            model=method,
            analysis=None,
        )
        store.add_journal_entry(
            kind="run.failed",
            title=f"Расчёт остановлен · {version['label']}",
            description=error_text,
            object_id=record["id"],
            object_name=record["name"],
            version_id=version["id"],
            version_label=version["label"],
            trust="red",
        )
    else:
        await _run_analysis(store, settings, record, version, parsed, method)

    result = version_view(store, version)
    if result is None:
        raise ServiceError(500, "internal_error", "Не удалось собрать ответ по версии")
    return result


@router.get(
    "/objects/{object_id}/versions",
    response_model=list[VersionSummary],
    summary="Список версий объекта",
)
def list_object_versions(object_id: str, store: StoreDep) -> list[VersionSummary]:
    """Версии объекта в порядке создания: от первой к последней.

    Адрес отвечает на GET, чтобы коллекцию версий можно было открыть прямо
    в браузере; POST на этот же путь создаёт новую версию.
    """
    record = store.get_object(object_id)
    if record is None:
        raise ServiceError(404, "object_not_found", f"Объект {object_id} не найден")
    return [
        version_summary(store, version) for version in store.list_versions(object_id)
    ]


async def _run_analysis(
    store: PlatformStore,
    settings: Settings,
    record: dict[str, Any],
    version: dict[str, Any],
    parsed: S2PData,
    method: str,
    *,
    parent_run_id: str | None = None,
    expect: str | None = None,
    attempt_key: str | None = None,
) -> None:
    """Выполнить расчёт в потоке и сохранить запуск с результатом или причиной ошибки."""
    started = perf_counter()
    duration_ms = 0
    try:
        if method == STATIC_MODEL_ID:
            result = await run_in_threadpool(
                analyze,
                parsed,
                f0_hz=record["f0_hz"],
                bw_hz=record["bw_hz"],
                perturbations=settings.analysis_perturbations,
            )
        else:
            result = await run_in_threadpool(
                analyze_ml, parsed, record, version["source"], method, settings
            )
    except Exception as exc:
        logger.exception("Расчёт версии %s методом %s завершился ошибкой", version["id"], method)
        error_text = (
            str(exc)
            if isinstance(exc, ValueError)
            else "Не удалось рассчитать матрицу M и Q по загруженному файлу"
        )
        failure_trust = (
            "red" if method == STATIC_MODEL_ID or isinstance(exc, IncompatibleModel) else "unknown"
        )
        run = store.create_run(
            version["id"],
            status="error",
            trust=failure_trust,
            trust_reason="ошибка статичного расчёта"
            if method == STATIC_MODEL_ID
            else "ML-расчёт не завершён",
            duration_ms=int((perf_counter() - started) * 1000),
            error_text=error_text,
            model=method,
            parent_run_id=parent_run_id,
            expect=expect,
            attempt_key=attempt_key,
            analysis=None,
            ml_result=(
                exc.response if isinstance(exc, (MLMethodError, MLIncompatibleModel)) else None
            ),
        )
        store.add_journal_entry(
            kind="run.failed",
            title=f"Расчёт остановлен · {version['label']}",
            description=error_text,
            object_id=record["id"],
            object_name=record["name"],
            version_id=version["id"],
            version_label=version["label"],
            run_id=run["id"],
            trust=failure_trust,
        )
        return

    duration_ms = int((perf_counter() - started) * 1000)
    run = store.create_run(
        version["id"],
        status="done",
        trust=result.trust,
        trust_reason=result.trust_reason,
        duration_ms=duration_ms,
        error_text=None,
        model=method,
        parent_run_id=parent_run_id,
        expect=expect,
        attempt_key=attempt_key,
        analysis=result.payload,
    )
    metrics = result.payload.get("metrics", {})
    store.add_journal_entry(
        kind="run.completed",
        title=f"Расчёт M и Q завершён · {version['label']}",
        description=(
            f"доверие {TRUST_LABELS.get(result.trust, result.trust)}"
            f" · Q {metrics.get('q')}"
            f" · {duration_ms} мс"
        ),
        object_id=record["id"],
        object_name=record["name"],
        version_id=version["id"],
        version_label=version["label"],
        run_id=run["id"],
        trust=result.trust,
    )


@router.get(
    "/versions/{version_id}",
    response_model=VersionView,
    summary="Версия, запуск и результат статичного расчёта",
)
def get_version(version_id: str, store: StoreDep) -> VersionView:
    version = store.get_version(version_id)
    if version is None:
        raise ServiceError(404, "version_not_found", f"Версия {version_id} не найдена")
    result = version_view(store, version)
    if result is None:
        raise ServiceError(404, "object_not_found", "Объект версии не найден")
    return result


@router.post(
    "/versions/{version_id}/decisions",
    response_model=DecisionView,
    status_code=201,
    summary="Записать решение по версии",
)
def create_decision(
    version_id: str,
    payload: DecisionCreate,
    store: StoreDep,
) -> DecisionView:
    """Зафиксировать решение инженера (допуск к сборке) и записать его в журнал."""
    version = store.get_version(version_id)
    if version is None:
        raise ServiceError(404, "version_not_found", f"Версия {version_id} не найдена")
    record = store.get_object(version["object_id"])
    if record is None:
        raise ServiceError(404, "object_not_found", "Объект версии не найден")

    compared_label: str | None = None
    if payload.compare_with:
        compared = store.get_version(payload.compare_with)
        if compared is None or compared["object_id"] != record["id"]:
            raise ServiceError(
                422,
                "validation_error",
                "Версия для сравнения не найдена",
                {"issues": ["compare_with должен указывать на версию того же объекта"]},
            )
        compared_label = compared["label"]

    comment = (payload.comment or "").strip() or None
    decision = store.create_decision(
        version_id,
        action=payload.action,
        comment=comment,
        based_on=payload.compare_with,
    )
    run = store.latest_run(version_id)
    based_on_text = (
        f"после сравнения {compared_label} → {version['label']}" if compared_label else None
    )
    store.add_journal_entry(
        kind="decision.accepted",
        title=f"{version['label']} допущена к сборке",
        description=" · ".join(part for part in (record["name"], based_on_text, comment) if part),
        object_id=record["id"],
        object_name=record["name"],
        version_id=version["id"],
        version_label=version["label"],
        run_id=run["id"] if run else None,
        trust=run.get("trust") if run else None,
    )
    return DecisionView.model_validate(decision)
