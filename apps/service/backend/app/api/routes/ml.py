"""Доступные серверу методы извлечения M/Q."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.analysis.ml import methods
from app.core.config import Settings, get_settings

router = APIRouter(tags=["ml"])


@router.get("/ml/methods")
def list_methods(settings: Annotated[Settings, Depends(get_settings)]) -> list[dict]:
    return methods(settings)
