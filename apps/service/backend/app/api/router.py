"""Сборка маршрутов версии API."""

from fastapi import APIRouter

from app.api.routes import agent, health, journal, ml, objects, versions

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(ml.router)
api_router.include_router(objects.router)
api_router.include_router(versions.router)
api_router.include_router(journal.router)
api_router.include_router(agent.router)
