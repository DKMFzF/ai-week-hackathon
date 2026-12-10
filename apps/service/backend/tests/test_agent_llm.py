"""Проверки границы между LLM и фактами расчёта."""

import json

import pytest

from app.agent import llm_client
from app.analysis.agent_policy import recommendation
from app.core.config import Settings


@pytest.fixture
def context():
    return {
        "version": {"id": "v2", "object": "Канал 2", "topology": [[1, 2]], "source": "cst"},
        "history": [
            {
                "run_id": "r2",
                "algorithm": "cnn",
                "model": {"name": "cnn", "version": "v1"},
                "trust": "unknown",
                "checks": {
                    "conditions": {"status": "pass"},
                    "ranges": {"status": "pass"},
                    "reconstruction": {"status": "fail", "value": 0.018, "threshold": 0.01},
                    "stability": {"status": "unknown"},
                },
            }
        ],
        "decisions": [],
        "prev_versions": [],
        "limits": {
            "steps_left": 3,
            "allowed": ["tune_config", "train_request", "escalate"],
            "algorithms": ["cnn_trf"],
            "tried": ["cnn"],
            "closed": [],
        },
    }


@pytest.fixture
def settings():
    return Settings(_env_file=None, llm_api_key="key", llm_model="test")


def test_invalid_llm_action_uses_rule_and_preserves_unknown(monkeypatch, context, settings):
    monkeypatch.setattr(
        llm_client,
        "_call_llm",
        lambda *args: json.dumps(
            {
                "action": "accept_result",
                "params": {"caveats": []},
                "explanation": "Пройдено",
                "based_on": ["check:stability"],
            }
        ),
    )
    result = llm_client.decide_next_step(context, settings)
    assert result["fallback"] is True
    assert result["action"] == "tune_config"
    assert result["params"]["algorithm"] == "cnn_trf"


def test_valid_action_cannot_inject_explanation_or_sources(monkeypatch, context, settings):
    rule = recommendation(context)
    raw = {
        "action": rule["action"],
        "params": rule["params"],
        "explanation": "Неизвестный параметр равен 999",
        "based_on": ["invented"],
    }
    monkeypatch.setattr(llm_client, "_call_llm", lambda *args: json.dumps(raw))
    result = llm_client.decide_next_step(context, settings)
    assert result["fallback"] is False
    assert result["explanation"] == rule["explanation"]
    assert result["based_on"] == rule["based_on"]


def test_no_history_or_exhausted_budget_stops_before_llm(monkeypatch, context, settings):
    monkeypatch.setattr(llm_client, "_call_llm", lambda *args: pytest.fail("LLM called"))
    context["limits"]["steps_left"] = 0
    with pytest.raises(ValueError):
        llm_client.decide_next_step(context, settings)
    context["history"] = []
    with pytest.raises(ValueError):
        llm_client.decide_next_step(context, settings)


def test_report_handles_unknown_and_rejects_invented_text(monkeypatch, context, settings):
    monkeypatch.setattr(llm_client, "_call_llm", lambda *args: '{"title":"выдуманный отчёт"}')
    context["final_decision"] = {"action": "escalate", "params": {}, "outcome": "accepted"}
    report = llm_client.generate_report(context, "engineer", settings)
    assert report["fallback"] is True
    assert "устойчивость: нет данных" in report["trust_summary"]
    assert "0.018" in report["trust_summary"]
    assert "выдуманный" not in str(report)
    assert "Инженер принял предложение" in report["decision_and_next_step"]


def test_generation_trace_shows_llm_path(monkeypatch, context, settings):
    """Путь генерации фиксирует запрос к LLM, её ответ и принятие правилами."""
    rule = recommendation(context)
    proposal = {
        "action": rule["action"],
        "params": rule["params"],
        "explanation": "выбран метод",
        "based_on": ["run:r2"],
    }
    monkeypatch.setattr(llm_client, "_call_llm", lambda *args: json.dumps(proposal))
    events = []
    result = llm_client.decide_next_step(context, settings, trace=events.append)
    assert result["fallback"] is False
    assert [event["stage"] for event in events] == [
        "rule",
        "llm_request",
        "llm_response",
        "validated",
    ]
    assert events[1]["model"] == "test"
    assert events[2]["text"] == json.dumps(proposal)
    assert events[2]["characters"] == len(json.dumps(proposal))


def test_generation_trace_records_fallback_reason(monkeypatch, context, settings):
    """При сбое LLM путь генерации показывает причину резервного правила."""

    def unavailable(*_args):
        raise OSError("LLM недоступна")

    monkeypatch.setattr(llm_client, "_call_llm", unavailable)
    events = []
    result = llm_client.decide_next_step(context, settings, trace=events.append)
    assert result["fallback"] is True
    assert [event["stage"] for event in events] == ["rule", "llm_request", "fallback"]
    assert "LLM недоступна" in events[-1]["reason"]


def test_stream_parser_collects_reasoning_and_answer():
    """SSE-поток разделяет размышления модели и итоговый текст ответа."""
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"сравниваю"}}]}',
        "",
        'data: {"choices":[{"delta":{"content":"{\\"action\\":"}}]}',
        'data: {"choices":[{"delta":{"content":"\\"escalate\\"}"}}]}',
        "data: [DONE]",
    ]
    events = []
    text = llm_client._read_stream(lines, events.append)
    assert text == '{"action":"escalate"}'
    assert [event["kind"] for event in events] == ["reasoning", "answer", "answer"]
    assert events[0]["delta"] == "сравниваю"


def test_generation_trace_streams_model_text(monkeypatch, context, settings):
    """Модель отдаёт текст по частям, и каждая часть попадает в журнал."""
    rule = recommendation(context)
    proposal = {
        "action": rule["action"],
        "params": rule["params"],
        "explanation": "выбран метод",
        "based_on": ["run:r2"],
    }
    raw = json.dumps(proposal)

    def fake_call(_prompt, _payload, _settings, trace=None):
        if trace is not None:
            trace({"stage": "llm_delta", "title": "", "kind": "reasoning", "delta": "думаю"})
            trace({"stage": "llm_delta", "title": "", "kind": "answer", "delta": raw})
        return raw

    monkeypatch.setattr(llm_client, "_call_llm", fake_call)
    events = []
    result = llm_client.decide_next_step(context, settings, trace=events.append)
    assert result["fallback"] is False
    deltas = [event for event in events if event["stage"] == "llm_delta"]
    assert [event["kind"] for event in deltas] == ["reasoning", "answer"]
    assert deltas[1]["delta"] == raw


def test_report_generation_trace_marks_template_fallback(monkeypatch, context, settings):
    """Отчёт по шаблону тоже попадает в журнал генерации."""
    monkeypatch.setattr(llm_client, "_call_llm", lambda *args: '{"title":"выдуманный"}')
    context["final_decision"] = {"action": "escalate", "params": {}, "outcome": "accepted"}
    events = []
    report = llm_client.generate_report(context, "engineer", settings, trace=events.append)
    assert report["fallback"] is True
    assert [event["stage"] for event in events] == ["llm_request", "llm_response", "fallback"]


def test_customer_report_hides_methods_and_ids(monkeypatch, context, settings):
    monkeypatch.setattr(llm_client, "_call_llm", lambda *args: (_ for _ in ()).throw(OSError()))
    report = llm_client.generate_report(context, "customer", settings)
    assert "cnn" not in str(report)
    assert "r2" not in str(report)
    assert "нет данных" in report["trust_summary"]


def test_train_recipe_references_sources_without_invented_bounds(context, settings):
    context["history"][-1]["checks"]["ranges"] = {"status": "fail", "out_of_range": ["Q"]}
    context["prev_versions"] = [{"id": "v1", "failed": ["ranges"]}]
    result = llm_client.build_train_recipe(context, settings)
    assert result["target_status"] == "draft"
    assert result["data_sources"] == ["v1", "v2"]
    assert result["ranges"]["out_of_range"] == ["Q"]
    assert result["ranges"]["bounds"] is None


def test_llm_can_choose_another_allowed_method(monkeypatch, context, settings):
    context["limits"]["algorithms"] = ["cnn_trf", "jax_m2"]
    rule = recommendation(context)
    proposal = {
        "action": "tune_config",
        "params": {**rule["params"], "algorithm": "jax_m2"},
        "explanation": "выбран метод",
        "based_on": ["run:r2"],
    }
    monkeypatch.setattr(llm_client, "_call_llm", lambda *args: json.dumps(proposal))
    result = llm_client.decide_next_step(context, settings)
    assert result["fallback"] is False
    assert result["params"]["algorithm"] == "jax_m2"
    assert "jax_m2" in result["explanation"]


def test_llm_cannot_choose_rejected_method_or_change_config(monkeypatch, context, settings):
    context["limits"]["algorithms"] = ["cnn_trf", "jax_m2"]
    context["decisions"] = [
        {"outcome": "rejected", "action": "tune_config", "params": {"algorithm": "jax_m2"}}
    ]
    rule = recommendation(context)
    proposal = {
        "action": "tune_config",
        "params": {**rule["params"], "algorithm": "jax_m2"},
        "explanation": "выбран метод",
        "based_on": ["run:r2"],
    }
    monkeypatch.setattr(llm_client, "_call_llm", lambda *args: json.dumps(proposal))
    assert llm_client.decide_next_step(context, settings)["params"]["algorithm"] == "cnn_trf"
    proposal["params"]["algorithm"] = "cnn_trf"
    proposal["params"]["config"] = {"max_nfev": 9999}
    assert llm_client.decide_next_step(context, settings)["fallback"] is True
