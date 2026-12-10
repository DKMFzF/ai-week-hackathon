"""Проверки правил и сохранения рекомендаций."""

import json
import time

from app.analysis.agent_policy import recommendation


def context(statuses):
    return {
        "history": [{"run_id": "r1", "checks": {k: {"status": v} for k, v in statuses.items()}}],
        "version": {"source": "cst"},
        "limits": {
            "allowed": ["accept_result", "tune_config", "train_request", "escalate"],
            "algorithms": ["cnn_trf", "trf"],
            "tried": ["cnn"],
            "closed": [],
        },
        "decisions": [],
        "prev_versions": [],
    }


def make_version(store, object_id, *, s2p_content=b"data"):
    """Создать версию с обязательными полями формы загрузки .s2p."""
    return store.create_version(
        object_id,
        source="cst",
        sample_no=None,
        assembly_state="standalone",
        change_note="тестовая версия",
        s2p_filename="test.s2p",
        s2p_content=s2p_content,
    )


def test_unknown_check_is_not_accepted():
    ctx = context({"conditions": "pass", "ranges": "pass", "reconstruction": "pass"})
    assert recommendation(ctx)["action"] == "escalate"


def test_failed_reconstruction_can_offer_registered_method_with_unknown_stability():
    ctx = context({"conditions": "pass", "ranges": "pass", "reconstruction": "fail"})
    result = recommendation(ctx)
    assert result["action"] == "tune_config"
    assert result["params"]["algorithm"] == "cnn_trf"


def test_rejected_method_is_not_proposed_again():
    ctx = context({"conditions": "pass", "ranges": "pass", "reconstruction": "fail"})
    ctx["decisions"] = [
        {"action": "tune_config", "outcome": "rejected", "params": {"algorithm": "cnn_trf"}}
    ]
    assert recommendation(ctx)["params"]["algorithm"] == "trf"


def test_agent_state_is_saved_and_ws_restores_it(client, monkeypatch):
    monkeypatch.setenv("CASE02_LLM_API_KEY", "")
    from app.core.config import get_settings

    get_settings.cache_clear()
    store = client.app.state.store
    obj = store.create_object(name="test", n_resonators=12, f0_hz=1e9, bw_hz=1e6, topology=[])
    ver = make_version(store, obj["id"])
    checks = [
        {"kind": k, "status": "pass"}
        for k in ("conditions", "ranges", "reconstruction", "stability")
    ]
    store.create_run(
        ver["id"], status="done", model="cnn", trust="green", analysis={"checks": checks}
    )
    url = f"/api/v1/versions/{ver['id']}/agent"
    assert client.post(url + "/start").status_code == 200
    for _ in range(100):
        state = client.get(url).json()
        if state["status"] == "pending":
            break
        time.sleep(0.01)
    assert state["proposal"]["action"] == "accept_result"
    with client.websocket_connect(url + "/ws") as socket:
        assert socket.receive_json()["state"]["proposal"]["id"] == state["proposal"]["id"]
    result = client.post(
        url + "/decision", json={"proposal_id": state["proposal"]["id"], "outcome": "accepted"}
    )
    assert result.status_code == 200
    assert client.get(url).json()["decisions"][0]["outcome"] == "accepted"
    assert (
        client.post(
            url + "/decision", json={"proposal_id": state["proposal"]["id"], "outcome": "accepted"}
        ).status_code
        == 409
    )


def test_ws_starts_recommendation_before_button_and_streams_generation(client, monkeypatch):
    """Агент сам запускает вызов LLM после завершения цикла и отдаёт путь генерации."""
    monkeypatch.setenv("CASE02_LLM_API_KEY", "")
    from app.core.config import get_settings

    get_settings.cache_clear()
    store = client.app.state.store
    obj = store.create_object(name="test", n_resonators=12, f0_hz=1e9, bw_hz=1e6, topology=[])
    ver = make_version(store, obj["id"])
    checks = [
        {"kind": kind, "status": "pass"}
        for kind in ("conditions", "ranges", "reconstruction", "stability")
    ]
    store.create_run(
        ver["id"], status="done", model="cnn", trust="green", analysis={"checks": checks}
    )
    # Предыдущий цикл завершён: кнопку «Подобрать метод с ИИ» не нажимали.
    store.save_agent_session(
        ver["id"],
        {
            "version_id": ver["id"],
            "status": "complete",
            "steps": 0,
            "proposal": None,
            "decisions": [],
            "closed": [],
            "draft": None,
            "generation": None,
            "exhausted": False,
            "intent": "improve",
        },
    )
    url = f"/api/v1/versions/{ver['id']}/agent"
    state = None
    with client.websocket_connect(url + "/ws") as socket:
        for _ in range(100):
            message = socket.receive_json()
            if message.get("type") == "agent.state":
                state = message["state"]
            if state and state["status"] == "pending":
                break
    assert state is not None and state["proposal"] is not None
    assert state["proposal"]["action"] in ("accept_result", "tune_config")
    assert state["steps"] == 1
    generation = state["generation"]
    assert generation["status"] == "done"
    assert generation["source"] == "improve"
    stages = [event["stage"] for event in generation["events"]]
    assert stages[0] == "queued"
    assert {"context", "rule", "fallback"}.issubset(stages)
    assert stages[-1] == "proposal"
    # Без ключа LLM путь генерации фиксирует резервное правило и его причину.
    assert generation["fallback"] is True
    assert client.get(url).json()["generation"]["status"] == "done"


def test_generation_keeps_streamed_model_text(client, monkeypatch):
    """Сгенерированный текст модели сохраняется в состоянии для интерфейса."""
    import app.agent.llm_client as llm_client

    proposal = {
        "action": "accept_result",
        "params": {"caveats": []},
        "explanation": "Модель советует принять результат",
        "based_on": ["run:r1"],
    }
    raw = json.dumps(proposal)

    def fake_call(_prompt, _payload, _settings, trace=None):
        if trace is not None:
            trace(
                {
                    "stage": "llm_delta",
                    "title": "Ход рассуждений",
                    "kind": "reasoning",
                    "delta": "Проверки пройдены.",
                }
            )
            trace(
                {
                    "stage": "llm_delta",
                    "title": "Ответ модели",
                    "kind": "answer",
                    "delta": raw,
                }
            )
        return raw

    monkeypatch.setattr(llm_client, "_call_llm", fake_call)
    store = client.app.state.store
    obj = store.create_object(name="test", n_resonators=12, f0_hz=1e9, bw_hz=1e6, topology=[])
    ver = make_version(store, obj["id"])
    checks = [
        {"kind": kind, "status": "pass"}
        for kind in ("conditions", "ranges", "reconstruction", "stability")
    ]
    store.create_run(
        ver["id"], status="done", model="cnn", trust="green", analysis={"checks": checks}
    )
    url = f"/api/v1/versions/{ver['id']}/agent"
    client.post(url + "/start")
    state = wait_for_state(client, url, lambda item: item["status"] == "pending")
    generation = state["generation"]
    assert generation["status"] == "done"
    assert generation["reasoning"] == "Проверки пройдены."
    assert json.loads(generation["text"])["explanation"] == proposal["explanation"]
    assert generation["model"] is None


def wait_for_state(client, url: str, predicate):
    """Дождаться состояния агента: задания выполняются в фоновой задаче."""
    state = client.get(url).json()
    for _ in range(300):
        if predicate(state):
            return state
        time.sleep(0.01)
        state = client.get(url).json()
    return state


def test_repeated_action_is_not_offered_again(client, monkeypatch):
    """Принятое действие не предлагается повторно: сессия сразу исчерпана."""
    monkeypatch.setenv("CASE02_LLM_API_KEY", "")
    from app.core.config import get_settings

    get_settings.cache_clear()
    store = client.app.state.store
    obj = store.create_object(name="test", n_resonators=12, f0_hz=1e9, bw_hz=1e6, topology=[])
    ver = make_version(store, obj["id"])
    checks = [
        {"kind": kind, "status": "pass"}
        for kind in ("conditions", "ranges", "reconstruction", "stability")
    ]
    store.create_run(
        ver["id"], status="done", model="cnn", trust="green", analysis={"checks": checks}
    )
    url = f"/api/v1/versions/{ver['id']}/agent"

    assert client.post(url + "/start").status_code == 200
    state = wait_for_state(client, url, lambda item: item["status"] == "pending")
    assert state["proposal"]["action"] == "accept_result"
    assert (
        client.post(
            url + "/decision",
            json={"proposal_id": state["proposal"]["id"], "outcome": "accepted"},
        ).status_code
        == 200
    )
    state = wait_for_state(
        client, url, lambda item: item["status"] == "complete" and bool(item.get("engineer_report"))
    )
    # Подбор метода дал бы то же действие — повторно его не предлагаем.
    assert state["exhausted"] is True
    steps = state["steps"]

    again = client.post(url + "/suggest?intent=improve")
    assert again.status_code == 200
    assert again.json()["exhausted"] is True
    assert again.json()["steps"] == steps
    assert again.json()["proposal"] is None


def test_duplicate_suggestion_stops_the_agent(client, monkeypatch):
    """Даже при отклонении агент не предлагает то же действие второй раз."""
    import app.api.routes.agent as route

    monkeypatch.setenv("CASE02_LLM_API_KEY", "")
    from app.core.config import get_settings

    get_settings.cache_clear()

    def same_step(_context, _settings):
        return {
            "action": "accept_result",
            "params": {"caveats": []},
            "explanation": "Тестовое предложение",
            "based_on": [],
            "fallback": True,
        }

    monkeypatch.setattr(route, "decide_next_step", same_step)
    store = client.app.state.store
    obj = store.create_object(name="test", n_resonators=12, f0_hz=1e9, bw_hz=1e6, topology=[])
    ver = make_version(store, obj["id"])
    checks = [
        {"kind": kind, "status": "pass"}
        for kind in ("conditions", "ranges", "reconstruction", "stability")
    ]
    store.create_run(
        ver["id"], status="done", model="cnn", trust="green", analysis={"checks": checks}
    )
    url = f"/api/v1/versions/{ver['id']}/agent"

    client.post(url + "/start")
    state = wait_for_state(client, url, lambda item: item["status"] == "pending")
    assert (
        client.post(
            url + "/decision",
            json={"proposal_id": state["proposal"]["id"], "outcome": "rejected"},
        ).status_code
        == 200
    )
    state = wait_for_state(client, url, lambda item: bool(item.get("exhausted")))
    assert state["status"] == "complete"
    assert state["proposal"] is None
    # Новых вариантов нет: сессия завершается успешно и готовит итоговый отчёт,
    # а не просит инженера разбираться вручную.
    assert "требуется решение инженера" not in state["message"].lower()
    assert "Все решения приняты" in state["message"]
    assert state["engineer_report"]


def test_approved_recommendation_reruns_module_and_records_parent(client, monkeypatch):
    import app.analysis.agent_context as agent_context
    import app.api.routes.agent as route

    def available(_settings):
        return [{"id": "jax_m2", "title": "JAX M2", "available": True, "reason": None}]

    monkeypatch.setattr(agent_context, "methods", available)
    monkeypatch.setattr(agent_context, "ml_passport_applicable", lambda *_: True)
    monkeypatch.setattr(route, "methods", available)
    monkeypatch.setattr(route, "ml_passport_applicable", lambda *_: True)
    monkeypatch.setattr(route, "parse_s2p", lambda content: content)

    async def fake_run(store, settings, record, version, parsed, method, **kwargs):
        assert method == "jax_m2"
        assert parsed == b"data"
        checks = [
            {"kind": k, "status": "pass", "value": 0.001 if k == "reconstruction" else None}
            for k in ("conditions", "ranges", "reconstruction", "stability")
        ]
        store.create_run(
            version["id"],
            status="done",
            model=method,
            trust="green",
            analysis={"checks": checks},
            **kwargs,
        )

    monkeypatch.setattr(route, "_run_analysis", fake_run)
    store = client.app.state.store
    obj = store.create_object(name="test", n_resonators=12, f0_hz=1e9, bw_hz=1e6, topology=[])
    ver = make_version(store, obj["id"])
    checks = [
        {
            "kind": k,
            "status": "fail" if k == "reconstruction" else "pass",
            "value": 0.1 if k == "reconstruction" else None,
        }
        for k in ("conditions", "ranges", "reconstruction", "stability")
    ]
    first = store.create_run(
        ver["id"], status="done", model="cnn", trust="red", analysis={"checks": checks}
    )
    url = f"/api/v1/versions/{ver['id']}/agent"
    client.post(url + "/start")
    for _ in range(100):
        state = client.get(url).json()
        if state["status"] == "pending":
            break
        time.sleep(0.01)
    assert state["proposal"]["action"] == "tune_config"
    assert (
        client.post(
            url + "/decision", json={"proposal_id": state["proposal"]["id"], "outcome": "accepted"}
        ).status_code
        == 200
    )
    for _ in range(100):
        state = client.get(url).json()
        if state["status"] == "pending" and state["steps"] == 2:
            break
        time.sleep(0.01)
    assert state["proposal"]["action"] == "accept_result"
    latest = store.latest_run(ver["id"])
    assert latest["parent_run_id"] == first["id"]
    assert latest["expect"] == "reconstruction"
    assert "jax_m2" in latest["attempt_key"]
    decisions = store.list_decisions(ver["id"])
    assert decisions[0]["outcome"] == "accepted"
    assert decisions[1]["outcome"] == "pending"


def test_all_eight_demo_scenarios(client):
    import json

    from app.analysis.agent_demo import DIRECTORY

    items = client.get("/api/v1/agent/demos").json()
    assert len(items) == 8
    for item in items:
        number = item["id"]
        response = client.get(f"/api/v1/agent/demos/{number}")
        assert response.status_code == 200
        demo = response.json()
        assert demo["demonstration"] is True
        source = json.loads((DIRECTORY / f"scenario_{number:02}.json").read_text())
        original_steps = source.get("steps") or [source]
        expected = [
            s["expected_output"].get("action", s["expected_output"].get("backend_action"))
            for s in original_steps
        ]
        assert [step["decision"]["action"] for step in demo["steps"]] == expected


def test_real_static_run_produces_persisted_recommendation_and_reports(client, monkeypatch):
    from pathlib import Path

    from app.core.config import get_settings

    monkeypatch.setenv("CASE02_LLM_API_KEY", "")
    get_settings.cache_clear()
    obj = client.post(
        "/api/v1/objects",
        json={"name": "integration", "n_resonators": 12, "f0_hz": 12.73e9, "bw_hz": 36e6},
    ).json()
    fixture = Path(__file__).parent / "fixtures" / "ku-12-channel-3.s2p"
    with fixture.open("rb") as file:
        response = client.post(
            f"/api/v1/objects/{obj['id']}/versions",
            data={"source": "bench", "change_note": "измерение"},
            files={"file": (fixture.name, file, "application/octet-stream")},
        )
    assert response.status_code == 201
    version = response.json()
    assert version["run"]["status"] == "done"
    base = f"/api/v1/versions/{version['id']}"
    assert client.post(base + "/agent/suggest").status_code == 200
    for _ in range(500):
        state = client.get(base + "/agent").json()
        if state["status"] == "pending":
            break
        time.sleep(0.01)
    assert state["proposal"]["run_id"] == version["run"]["id"]
    assert (
        client.post(
            base + "/agent/decide",
            json={"proposal_id": state["proposal"]["id"], "outcome": "accepted"},
        ).status_code
        == 200
    )
    for _ in range(500):
        state = client.get(base + "/agent").json()
        if state["status"] == "complete":
            break
        time.sleep(0.01)
    assert state["engineer_report"]["audience"] == "engineer"
    assert client.post(base + "/report").status_code == 200
    for _ in range(500):
        state = client.get(base + "/agent").json()
        if state.get("customer_report"):
            break
        time.sleep(0.01)
    assert state["customer_report"]["audience"] == "customer"
    assert state["decisions"][0]["outcome"] == "accepted"

    # Готовый отчёт для заказчика — финальный этап: повторный вызов его не перезапускает.
    repeated = client.post(base + "/report")
    assert repeated.status_code == 200
    assert repeated.json()["status"] == "complete"
    assert repeated.json()["customer_report"] == state["customer_report"]
    assert client.get(base + "/agent").json() == state


def test_catalog_does_not_offer_incompatible_ml_methods(client, monkeypatch):
    import app.analysis.agent_context as agent_context

    monkeypatch.setattr(
        agent_context,
        "methods",
        lambda _: [{"id": "cnn_trf", "available": True, "title": "CNN + TRF", "reason": None}],
    )
    store = client.app.state.store
    obj = store.create_object(
        name="wrong topology", n_resonators=10, f0_hz=1e9, bw_hz=1e6, topology=[]
    )
    ver = make_version(store, obj["id"])
    store.create_run(
        ver["id"],
        status="done",
        model="static-m12-v1",
        trust="red",
        analysis={
            "checks": [
                {"kind": "conditions", "status": "pass"},
                {"kind": "reconstruction", "status": "fail"},
            ]
        },
    )
    from app.core.config import get_settings

    ctx = agent_context.build_context(store, ver, {"steps": 0}, get_settings())
    assert ctx["limits"]["algorithms"] == []
    assert "tune_config" not in ctx["limits"]["allowed"]
