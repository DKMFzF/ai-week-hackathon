"""Маршруты объектов."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.api.views import format_summary, object_view
from app.core.errors import ServiceError
from app.schemas.objects import ObjectCreate, ObjectView
from app.storage import PlatformStore

router = APIRouter(tags=["objects"])


def get_store(request: Request) -> PlatformStore:
    """Хранилище, созданное в lifespan приложения."""
    return request.app.state.store


StoreDep = Annotated[PlatformStore, Depends(get_store)]


@router.get("/objects", response_model=list[ObjectView], summary="Список объектов")
def list_objects(store: StoreDep) -> list[ObjectView]:
    return [object_view(store, record) for record in store.list_objects()]


@router.post("/objects", response_model=ObjectView, status_code=201, summary="Создать объект")
def create_object(payload: ObjectCreate, store: StoreDep) -> ObjectView:
    """Создать объект со всеми полями паспорта.

    Версии у нового объекта нет: интерфейс сразу предлагает создать первую
    версию и загрузить .s2p.
    """
    topology = payload.topology or [
        [index, index + 1] for index in range(1, payload.n_resonators)
    ]
    record = store.create_object(
        name=payload.name,
        n_resonators=payload.n_resonators,
        f0_hz=payload.f0_hz,
        bw_hz=payload.bw_hz,
        topology=topology,
        channel_no=payload.channel_no,
        parent_assembly_id=payload.parent_assembly_id,
    )
    store.add_journal_entry(
        kind="object.created",
        title=f"Создан объект «{record['name']}»",
        description=format_summary(
            record["n_resonators"], record["f0_hz"], record["bw_hz"]
        )
        + (f" · канал {record['channel_no']}" if record.get("channel_no") else ""),
        object_id=record["id"],
        object_name=record["name"],
    )
    return object_view(store, record)


@router.get(
    "/objects/{object_id}",
    response_model=ObjectView,
    summary="Объект с версиями и последним доверием",
)
def get_object(object_id: str, store: StoreDep) -> ObjectView:
    record = store.get_object(object_id)
    if record is None:
        raise ServiceError(404, "object_not_found", f"Объект {object_id} не найден")
    return object_view(store, record)
