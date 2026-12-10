"""Проверки правил и сохранения рекомендаций."""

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
    ver = store.create_version(obj["id"], source="cst", s2p_content=b"data")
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
