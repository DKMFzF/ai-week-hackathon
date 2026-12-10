"""Маршрут журнала платформы: полная история действий."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from app.api.routes.objects import StoreDep
from app.schemas.objects import JournalEntryView

router = APIRouter(tags=["journal"])


@router.get(
    "/journal",
    response_model=list[JournalEntryView],
    summary="История действий: объекты, версии, расчёты и решения",
)
def list_journal(
    store: StoreDep,
    object_id: Annotated[str | None, Query(description="Фильтр по объекту")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> list[JournalEntryView]:
    """Новые события первыми. Записи только добавляются и не перезаписываются."""
    entries = store.list_journal(object_id=object_id, limit=limit)
    return [JournalEntryView.model_validate(entry) for entry in entries]
