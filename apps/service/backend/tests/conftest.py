from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app


@pytest.fixture()
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FastAPI:
    """Создать приложение без реальных подключений к облачным хранилищам."""
    monkeypatch.setenv("CASE02_VALKEY_HOST", "")
    monkeypatch.setenv("CASE02_VALKEY_USERNAME", "")
    monkeypatch.setenv("CASE02_VALKEY_PASSWORD", "")
    monkeypatch.setenv("CASE02_YDB_ENDPOINT", "")
    monkeypatch.setenv("CASE02_YDB_DATABASE", "")
    monkeypatch.setenv("CASE02_YDB_TOKEN", "")
    monkeypatch.setenv("CASE02_ML_CHECKPOINT", "")
    monkeypatch.setenv("CASE02_ML_JAX_CHECKPOINT", "")
    monkeypatch.setenv("CASE02_ML_BOUNDS_FILE", "")
    monkeypatch.setenv("CASE02_LLM_API_KEY", "")
    monkeypatch.setenv("CASE02_LLM_MODEL", "")
    monkeypatch.setenv("CASE02_LLM_FOLDER_ID", "")
    monkeypatch.setenv("CASE02_YDB_TOKEN_COMMAND", "")
    monkeypatch.setenv("CASE02_STORAGE_DIR", str(tmp_path / "storage"))
    get_settings.cache_clear()
    return create_app()


@pytest.fixture()
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client
