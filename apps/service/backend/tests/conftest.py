from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app


@pytest.fixture()
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """Создать приложение без реальных подключений к облачным хранилищам."""
    monkeypatch.setenv("CASE02_VALKEY_HOST", "")
    monkeypatch.setenv("CASE02_VALKEY_USERNAME", "")
    monkeypatch.setenv("CASE02_VALKEY_PASSWORD", "")
    monkeypatch.setenv("CASE02_YDB_ENDPOINT", "")
    monkeypatch.setenv("CASE02_YDB_DATABASE", "")
    monkeypatch.setenv("CASE02_YDB_TOKEN", "")
    get_settings.cache_clear()
    return create_app()


@pytest.fixture()
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client
