"""Точка входа HTTP API платформы СВЧ."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.router import api_router
from app.clients.valkey import close_valkey_client, create_valkey_client
from app.clients.ydb import close_ydb_connection, create_ydb_connection
from app.core.config import get_settings
from app.core.errors import register_error_handlers
from app.storage import create_store

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Подключить внешние хранилища и освободить их при остановке."""
    settings = get_settings()
    valkey_client = create_valkey_client(settings)

    ydb_connection = None
    try:
        ydb_connection = create_ydb_connection(settings)
    except Exception:
        logger.warning("Не удалось подключиться к YDB при старте", exc_info=True)

    app.state.store = create_store(settings, ydb_connection)
    app.state.valkey = valkey_client
    app.state.ydb = ydb_connection

    yield

    close_ydb_connection(ydb_connection)
    close_valkey_client(valkey_client)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Извлечение эквивалентных параметров СВЧ-фильтра (кейс 02).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/", include_in_schema=False)
    def service_info() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": __version__,
            "api": settings.api_prefix,
            "docs": "/docs",
        }

    return app


app = create_app()
