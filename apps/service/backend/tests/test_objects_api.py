"""Проверки API объектов и версий со статичным расчётом."""

from pathlib import Path

from fastapi.testclient import TestClient
from httpx import Response

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE = FIXTURES / "ku-12-channel-3.s2p"

OBJECT_PAYLOAD = {
    "name": "Ку-12 тест",
    "n_resonators": 12,
    "f0_hz": 12.73e9,
    "bw_hz": 36e6,
    "channel_no": 3,
}

VERSION_FORM = {
    "source": "bench",
    "sample_no": "№4",
    "assembly_state": "standalone",
    "change_note": "Винт резонатора 3, +1/4 оборота",
}


def create_object(client: TestClient, **overrides) -> dict:
    payload = {**OBJECT_PAYLOAD, **overrides}
    response = client.post("/api/v1/objects", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


def upload_version(client: TestClient, object_id: str, name: str = SAMPLE.name) -> Response:
    with SAMPLE.open("rb") as file:
        return client.post(
            f"/api/v1/objects/{object_id}/versions",
            data=VERSION_FORM,
            files={"file": (name, file, "application/octet-stream")},
        )


def test_create_object_starts_without_versions(client: TestClient) -> None:
    body = create_object(client)

    assert body["name"] == OBJECT_PAYLOAD["name"]
    assert body["status"] == "draft"
    assert body["versions"] == []
    assert body["summary"] == "12 резонаторов · f0 12,73 ГГц · полоса 36 МГц"
    expected_topology = [[index, index + 1] for index in range(1, 12)]
    assert body["topology"] == expected_topology


def test_list_and_get_object(client: TestClient) -> None:
    created = create_object(client)

    listed = client.get("/api/v1/objects")
    detail = client.get(f"/api/v1/objects/{created['id']}")

    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [created["id"]]
    assert detail.status_code == 200
    assert detail.json()["id"] == created["id"]


def test_unknown_object_uses_error_contract(client: TestClient) -> None:
    response = client.get("/api/v1/objects/obj-missing")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "object_not_found"


def test_create_version_runs_static_analysis(client: TestClient) -> None:
    created = create_object(client)

    response = upload_version(client, created["id"])

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["label"] == "Версия 1"
    assert body["note"] == "ЗАМЕР НА СТЕНДЕ"
    assert body["s2p_filename"] == SAMPLE.name
    assert body["run"]["status"] == "done"
    assert body["run"]["trust"] in {"green", "yellow"}
    analysis = body["analysis"]
    assert analysis["model"] == "static-m12-v1"
    assert len(analysis["chart"]["frequencies_hz"]) == 401
    assert len(analysis["resonators"]) == 12
    assert analysis["matrix"]["size"] == 14
    assert [check["kind"] for check in analysis["checks"]] == [
        "conditions",
        "ranges",
        "reconstruction",
        "stability",
    ]


def test_version_result_is_available_from_object(client: TestClient) -> None:
    created = create_object(client)
    version = upload_version(client, created["id"]).json()

    detail = client.get(f"/api/v1/objects/{created['id']}").json()
    version_response = client.get(f"/api/v1/versions/{version['id']}")

    assert detail["status"] == "ready"
    assert len(detail["versions"]) == 1
    assert detail["versions"][0]["trust"] == version["analysis"]["trust"]
    assert version_response.status_code == 200
    assert version_response.json()["analysis"]["trust"] == version["analysis"]["trust"]


def test_list_versions_returns_created_versions(client: TestClient) -> None:
    created = create_object(client)
    empty = client.get(f"/api/v1/objects/{created['id']}/versions")
    first = upload_version(client, created["id"]).json()
    second = upload_version(client, created["id"]).json()

    listed = client.get(f"/api/v1/objects/{created['id']}/versions")

    assert empty.status_code == 200
    assert empty.json() == []
    assert listed.status_code == 200
    body = listed.json()
    assert [item["id"] for item in body] == [first["id"], second["id"]]
    assert [item["label"] for item in body] == ["Версия 1", "Версия 2"]
    assert body[0]["trust"] == first["analysis"]["trust"]


def test_list_versions_for_unknown_object(client: TestClient) -> None:
    response = client.get("/api/v1/objects/obj-missing/versions")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "object_not_found"


def test_version_requires_change_note(client: TestClient) -> None:
    created = create_object(client)
    payload = {**VERSION_FORM, "change_note": "   "}

    with SAMPLE.open("rb") as file:
        response = client.post(
            f"/api/v1/objects/{created['id']}/versions",
            data=payload,
            files={"file": (SAMPLE.name, file, "application/octet-stream")},
        )

    assert response.status_code == 422
    assert response.json()["error"]["message"] == "Опишите, что изменили в версии"


def test_invalid_s2p_returns_reasons(client: TestClient) -> None:
    created = create_object(client)

    response = client.post(
        f"/api/v1/objects/{created['id']}/versions",
        data=VERSION_FORM,
        files={"file": ("broken.s2p", b"not a touchstone file", "text/plain")},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_s2p"
    assert error["details"]["issues"]


def test_wrong_extension_is_rejected(client: TestClient) -> None:
    created = create_object(client)

    response = upload_version(client, created["id"], name="sample.txt")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_s2p"


def test_unsupported_topology_creates_version_with_error_run(client: TestClient) -> None:
    created = create_object(client, n_resonators=10)

    response = upload_version(client, created["id"])

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["run"]["status"] == "error"
    assert body["run"]["trust"] == "red"
    assert "10" in body["run"]["error_text"]
    assert body["analysis"] is None


def test_journal_records_object_version_and_run(client: TestClient) -> None:
    created = create_object(client)
    version = upload_version(client, created["id"]).json()

    entries = client.get("/api/v1/journal").json()

    assert [entry["kind"] for entry in entries[:3]] == [
        "run.completed",
        "version.created",
        "object.created",
    ]
    assert entries[0]["object_id"] == created["id"]
    assert entries[0]["version_id"] == version["id"]
    assert entries[0]["run_id"] == version["run"]["id"]
    assert entries[0]["trust"] == version["analysis"]["trust"]
    assert "Q" in entries[0]["description"]


def test_journal_records_rejected_upload(client: TestClient) -> None:
    created = create_object(client)

    response = client.post(
        f"/api/v1/objects/{created['id']}/versions",
        data=VERSION_FORM,
        files={"file": ("broken.s2p", b"not a touchstone file", "text/plain")},
    )

    assert response.status_code == 422
    entry = client.get("/api/v1/journal").json()[0]
    assert entry["kind"] == "version.rejected"
    assert entry["object_id"] == created["id"]
    assert entry["trust"] == "red"
    assert entry["description"]


def test_journal_filters_by_object(client: TestClient) -> None:
    first = create_object(client)
    second = create_object(client, name="Ку-12 второй")
    upload_version(client, first["id"])

    first_entries = client.get(f"/api/v1/journal?object_id={first['id']}").json()
    second_entries = client.get(f"/api/v1/journal?object_id={second['id']}").json()

    assert len(first_entries) == 3
    assert {entry["object_id"] for entry in first_entries} == {first["id"]}
    assert [entry["kind"] for entry in second_entries] == ["object.created"]


def test_decision_is_recorded_and_journaled(client: TestClient) -> None:
    created = create_object(client)
    first = upload_version(client, created["id"]).json()
    second = upload_version(client, created["id"]).json()

    assert client.get(f"/api/v1/objects/{created['id']}").json()["confirmed"] is False

    response = client.post(
        f"/api/v1/versions/{second['id']}/decisions",
        json={
            "action": "accept_for_assembly",
            "comment": "допускаем после сравнения",
            "compare_with": first["id"],
        },
    )

    assert response.status_code == 201, response.text
    decision = response.json()
    assert decision["version_id"] == second["id"]
    assert decision["based_on"] == first["id"]
    assert decision["actor"] == "engineer"

    entry = client.get("/api/v1/journal").json()[0]
    assert entry["kind"] == "decision.accepted"
    assert "допущена к сборке" in entry["title"]
    assert "Версия 1 → Версия 2" in entry["description"]
    assert "допускаем после сравнения" in entry["description"]

    confirmed = client.get(f"/api/v1/objects/{created['id']}").json()
    assert confirmed["confirmed"] is True


def test_decision_rejects_foreign_version(client: TestClient) -> None:
    first = create_object(client)
    second = create_object(client, name="Другой объект")
    own_version = upload_version(client, first["id"]).json()
    foreign_version = upload_version(client, second["id"]).json()

    response = client.post(
        f"/api/v1/versions/{own_version['id']}/decisions",
        json={"compare_with": foreign_version["id"]},
    )

    assert response.status_code == 422
    assert response.json()["error"]["message"] == "Версия для сравнения не найдена"


def test_decision_for_unknown_version(client: TestClient) -> None:
    response = client.post("/api/v1/versions/ver-missing/decisions", json={})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "version_not_found"

