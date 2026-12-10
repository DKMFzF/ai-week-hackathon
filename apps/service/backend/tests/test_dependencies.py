"""Проверки маршрута состояния внешних хранилищ."""

from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient


class FakeValkey:
    """Клиент Valkey, который отвечает или падает без сети."""

    def __init__(self, error: str | None = None) -> None:
        self._error = error

    def ping(self) -> bool:
        if self._error is not None:
            raise RuntimeError(self._error)
        return True


class FakeYdbTransaction:
    def __init__(self, error: str | None = None) -> None:
        self._error = error

    def execute(
        self,
        query: str,
        commit_tx: bool = False,
        settings: Any | None = None,
    ) -> None:
        if self._error is not None:
            raise RuntimeError(self._error)


class FakeYdbSession:
    def __init__(self, error: str | None = None) -> None:
        self._error = error

    def transaction(self) -> FakeYdbTransaction:
        return FakeYdbTransaction(self._error)


class FakeYdbConnection:
    """Соединение YDB с пулом сессий, повторяющим API SDK."""

    def __init__(self, error: str | None = None) -> None:
        self._error = error
        self.pool = self

    def acquire(self, timeout: float | None = None) -> FakeYdbSession:
        return FakeYdbSession(self._error)

    def release(self, session: FakeYdbSession) -> None:
        return None


def test_dependencies_not_configured(client: TestClient) -> None:
    response = client.get("/api/v1/health/dependencies")

    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "valkey": {"status": "not_configured", "latency_ms": None, "error": None},
        "ydb": {"status": "not_configured", "latency_ms": None, "error": None},
    }


def test_dependencies_ok_when_storages_answer(app: FastAPI) -> None:
    with TestClient(app) as client:
        app.state.valkey = FakeValkey()
        app.state.ydb = FakeYdbConnection()

        response = client.get("/api/v1/health/dependencies")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["valkey"]["status"] == "ok"
    assert body["ydb"]["status"] == "ok"
    assert body["valkey"]["latency_ms"] is not None


def test_dependencies_report_unavailable_storages(app: FastAPI) -> None:
    with TestClient(app) as client:
        app.state.valkey = FakeValkey("valkey is down")
        app.state.ydb = FakeYdbConnection("ydb is down")

        response = client.get("/api/v1/health/dependencies")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["valkey"] == {
        "status": "unavailable",
        "latency_ms": None,
        "error": "valkey is down",
    }
    assert body["ydb"] == {
        "status": "unavailable",
        "latency_ms": None,
        "error": "ydb is down",
    }
