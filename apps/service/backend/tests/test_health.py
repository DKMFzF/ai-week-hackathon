"""Проверки служебных маршрутов и контракта ошибок."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import __version__


def test_health_returns_service_state(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "Case 02 API",
        "version": __version__,
        "environment": "local",
    }


def test_root_returns_service_info(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["api"] == "/api/v1"
    assert response.json()["docs"] == "/docs"


def test_unknown_route_uses_error_contract(client: TestClient) -> None:
    response = client.get("/api/v1/unknown")

    assert response.status_code == 404
    assert response.json() == {"error": {"code": "http_404", "message": "Not Found"}}


def test_validation_errors_follow_contract(app: FastAPI) -> None:
    @app.get("/_test/items/{item_id}", include_in_schema=False)
    def read_item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    with TestClient(app) as client:
        response = client.get("/_test/items/not-a-number")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["message"] == "Некорректные параметры запроса"
    assert error["details"]


def test_cors_allows_frontend_origin(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"Origin": "http://localhost:3000"})

    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_cors_allows_any_local_dev_port(client: TestClient) -> None:
    # Если `next dev` занял не 3000-й порт, запрос создания версии не должен
    # блокироваться CORS.
    response = client.get("/api/v1/health", headers={"Origin": "http://localhost:3001"})

    assert response.headers["access-control-allow-origin"] == "http://localhost:3001"

