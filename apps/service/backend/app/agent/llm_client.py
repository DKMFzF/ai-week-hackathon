"""Клиент LLM и ограниченный фактами отчёт для инженера или заказчика.

Решения LLM принимаются только после проверки серверными правилами. Текст отчёта
собирается из проверяемых полей контекста: модель выбирает готовые формулировки,
поэтому не может добавить в отчёт данные, которых нет в расчёте.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

from app.analysis.agent_policy import (
    CHECK_LABELS,
    CHECKS,
    METHOD_LABELS,
    check_statuses,
    eligible_methods,
    recommendation,
)
from app.core.config import Settings

logger = logging.getLogger(__name__)
PROMPTS = Path(__file__).with_name("prompts")
REPORT_FIELDS = (
    "title",
    "what_computed",
    "trust_summary",
    "unreliable_and_caveats",
    "decision_and_next_step",
)
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_TRACE_TEXT = 2000
Trace = Callable[[dict[str, Any]], None]


class LLMResponseError(ValueError):
    """Ответ LLM не соответствует контракту."""


def _emit(trace: Trace | None, stage: str, title: str, **details: Any) -> None:
    """Передать этап генерации наблюдателю.

    Ошибка наблюдателя не должна ломать вызов LLM, поэтому она только логируется.
    """
    if trace is None:
        return
    try:
        trace({"stage": stage, "title": title, **details})
    except Exception:
        logger.debug("Не удалось записать этап генерации", exc_info=True)


def _read_stream(lines: Iterable[bytes | str], trace: Trace | None = None) -> str:
    """Собрать текст из SSE-потока Chat Completions и отдать его наблюдателю.

    Yandex Foundation Models присылает в ``delta`` два вида текста: размышления
    модели (``reasoning_content``) и итоговый ответ (``content``). В контракт
    возвращается только ответ, а клиент видит оба потока по мере генерации.
    """
    chunks: list[str] = []
    total = 0
    for raw in lines:
        total += len(raw)
        if total > MAX_RESPONSE_BYTES:
            raise LLMResponseError("Ответ LLM слишком большой")
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        document = json.loads(data)
        choices = document.get("choices") or [{}]
        delta = (choices[0] or {}).get("delta") or {}
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            _emit(trace, "llm_delta", "Ход рассуждений", kind="reasoning", delta=reasoning)
        piece = delta.get("content")
        if isinstance(piece, str) and piece:
            chunks.append(piece)
            _emit(trace, "llm_delta", "Ответ модели", kind="answer", delta=piece)
    return "".join(chunks)


def _call_llm(
    prompt: str,
    payload: dict[str, Any],
    settings: Settings,
    trace: Trace | None = None,
) -> str:
    if not settings.llm_api_key or not settings.llm_model:
        raise LLMResponseError("LLM не настроена")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Api-Key {settings.llm_api_key}",
    }
    if settings.llm_folder_id:
        headers["OpenAI-Project"] = settings.llm_folder_id
    body = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)},
        ],
        "temperature": 0,
        "max_tokens": 4096,
        # Стриминг включается только при наличии наблюдателя: так клиент видит,
        # как модель генерирует текст, не дожидаясь полного ответа.
        "stream": trace is not None,
    }
    request = urllib.request.Request(
        settings.llm_base_url,
        data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=settings.llm_timeout_seconds) as response:
        if trace is not None:
            text = _read_stream(response, trace)
        else:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise LLMResponseError("Ответ LLM слишком большой")
            document = json.loads(raw)
            text = document["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise LLMResponseError("Пустой ответ LLM")
    return text


def _parse_json(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str) or len(raw) > MAX_RESPONSE_BYTES:
        raise LLMResponseError("Некорректный ответ LLM")
    raw = raw.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if match:
        raw = match.group(1)
    value = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(LLMResponseError("NaN")))
    if not isinstance(value, dict):
        raise LLMResponseError("Ожидается JSON-объект")
    return value


def _safe_rule(context: dict[str, Any]) -> dict[str, Any]:
    if not context.get("history"):
        raise ValueError("Для рекомендации нужен завершённый расчёт")
    limits = context.get("limits") or {}
    if not isinstance(limits.get("steps_left"), int) or limits["steps_left"] <= 0:
        raise ValueError("Лимит обращений агента исчерпан")
    decision = recommendation(context)
    if decision.get("action") not in limits.get("allowed", []):
        raise ValueError("Нет разрешённого действия")
    return decision


def validate_agent_output(
    raw_text: str, context: dict[str, Any]
) -> tuple[bool, dict[str, Any] | None, str]:
    """Проверить предложение модели по текущему разрешённому правилу платформы.

    В ответ возвращаются серверные формулировки и основания, чтобы модель не
    могла включить в них непроверенные утверждения.
    """
    try:
        parsed = _parse_json(raw_text)
        expected = _safe_rule(context)
        if set(parsed) != {"action", "params", "explanation", "based_on"}:
            raise LLMResponseError("Некорректные поля предложения")
        if not isinstance(parsed["explanation"], str) or not parsed["explanation"].strip():
            raise LLMResponseError("Не задано объяснение")
        if not isinstance(parsed["based_on"], list) or not all(
            isinstance(item, str) for item in parsed["based_on"]
        ):
            raise LLMResponseError("Некорректное основание")
        if parsed["action"] != expected["action"] or not isinstance(parsed["params"], dict):
            raise LLMResponseError("Предложение не соответствует разрешённому правилу")
        if expected["action"] == "tune_config":
            params = parsed["params"]
            if (
                set(params) != {"algorithm", "config", "expect"}
                or params["algorithm"] not in eligible_methods(context)
                or params["config"] != expected["params"]["config"]
                or params["expect"] != expected["params"]["expect"]
            ):
                raise LLMResponseError("Метод или настройки не разрешены")
            method = params["algorithm"]
            expect_label = CHECK_LABELS.get(params["expect"], params["expect"])
            method_label = METHOD_LABELS.get(method, method)
            passed = check_statuses(context["history"][-1]["checks"])[params["expect"]] == "pass"
            expected = {
                **expected,
                "params": {**expected["params"], "algorithm": method},
                "explanation": (
                    f"Все проверки пройдены. Для сравнения предлагается повторить расчёт "
                    f"({method_label}); улучшение не гарантировано."
                    if passed
                    else (
                        f"Проверка {expect_label} не пройдена; "
                        f"предлагается повторить расчёт ({method_label})."
                    )
                ),
            }
        elif parsed["params"] != expected["params"]:
            raise LLMResponseError("Параметры действия не соответствуют правилу")
        return True, {**expected, "fallback": False}, ""
    except (ValueError, KeyError, TypeError) as exc:
        return False, None, str(exc)


def decide_next_step(
    context: dict[str, Any],
    settings: Settings,
    trace: Trace | None = None,
) -> dict[str, Any]:
    """Запросить одно предложение; при сбое вернуть разрешённое резервное решение."""
    fallback = _safe_rule(context)
    _emit(trace, "rule", "Проверено разрешённое действие", action=fallback["action"])
    try:
        prompt = (PROMPTS / "agent_system.txt").read_text(encoding="utf-8")
        _emit(trace, "llm_request", "Запрос к LLM API", model=settings.llm_model or "")
        raw = _call_llm(
            prompt, {"context": context, "server_candidate": fallback}, settings, trace
        )
        _emit(
            trace,
            "llm_response",
            "Ответ LLM получен",
            text=raw[:MAX_TRACE_TEXT],
            characters=len(raw),
        )
        valid, parsed, reason = validate_agent_output(raw, context)
        if not valid or parsed is None:
            raise LLMResponseError(reason)
        _emit(trace, "validated", "Ответ LLM принят серверными правилами")
        return parsed
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        logger.info("LLM недоступна или её предложение отклонено; используется резервное правило")
        _emit(
            trace,
            "fallback",
            "Использовано резервное правило",
            reason=(str(exc).strip() or "LLM недоступна")[:300],
        )
        return fallback


def _status(check: dict[str, Any]) -> str:
    state = check_statuses({"conditions": check})["conditions"]
    return {"pass": "пройдена", "fail": "не пройдена", "unknown": "нет данных"}[state]


def _check_text(name: str, check: dict[str, Any], *, include_value: bool) -> str:
    title = {
        "conditions": "условия применимости",
        "ranges": "диапазоны параметров",
        "reconstruction": "восстановление отклика",
        "stability": "устойчивость",
    }[name]
    result = f"{title}: {_status(check)}"
    value, threshold = check.get("value"), check.get("threshold")
    if include_value and value is not None and name != "conditions":
        v_str = f"{value:.4f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)
        result += f" ({v_str}"
        if threshold is not None:
            t_str = (
                f"{threshold:.4f}".rstrip("0").rstrip(".")
                if isinstance(threshold, float)
                else str(threshold)
            )
            result += f" при пороге {t_str}"
        result += ")"
    for key, label in (("out_of_range", "вне диапазона"), ("weak_params", "слабые параметры")):
        names = check.get(key)
        if isinstance(names, list) and names and all(isinstance(item, str) for item in names):
            result += f", {label}: {', '.join(names)}"
    return result


METHOD_TITLES = {
    "static-m12-v1": "статический расчёт",
    "cnn": "нейросеть",
    "cnn_trf": "нейросеть с локальным уточнением",
    "cnn_trf_upload": "нейросеть с уточнением TRF (CNN-TRF)",
    "trf": "многостартовая оптимизация",
    "jax_m1": "быстрая нейросеть (M1)",
    "jax_m2": "нейросеть с уточнением (M2)",
    "jax_m4s": "нейросеть с гомотопией (M4′)",
    "jax_q": "квантовая голова с уточнением (Q)",
    "jax_qc": "классическая голова с уточнением (Qc)",
}


def _report_candidates(context: dict[str, Any], audience: str) -> dict[str, list[str]]:
    version = context.get("version") or {}
    history = context.get("history") or []
    run = history[-1] if history else {}
    checks = run.get("checks") or {}
    decision = context.get("final_decision") or {}
    obj = version.get("object") or "изделие"
    source = {
        "synthetic": "синтетические данные",
        "cst": "электродинамический расчёт",
        "bench": "стендовый замер",
    }.get(version.get("source"), "источник не указан")
    title = (
        f"Отчёт по объекту «{obj}»"
        if audience == "engineer"
        else f"Итоговый отчёт для заказчика по объекту «{obj}»"
    )
    computed = f"Объект «{obj}» ({source})."
    if audience == "engineer" and history:
        details = []
        for idx, entry in enumerate(history, 1):
            rec = (entry.get("checks") or {}).get("reconstruction") or {}
            raw_method = entry.get("algorithm") or ""
            method = METHOD_TITLES.get(raw_method, raw_method or "базовый расчёт")
            text = f"Запуск №{idx} ({method})"
            if rec.get("value") is not None:
                val = rec["value"]
                v_str = f"{val:.4f}".rstrip("0").rstrip(".") if isinstance(val, float) else str(val)
                text += f" — ошибка восстановления {v_str}"
            details.append(text)
        computed += " " + "; ".join(details) + "."
    elif len(history) > 1:
        computed += f" Выполнено расчётов: {len(history)}."
    trust = {
        "green": "зелёный (высокое доверие)",
        "yellow": "жёлтый (требует внимания)",
        "red": "красный (низкое доверие)",
        "unknown": "не определён",
    }.get(run.get("trust"), "не определён")
    checks_summary = "; ".join(
        _check_text(kind, checks.get(kind) or {}, include_value=audience == "engineer")
        for kind in CHECKS
    )
    summary = (
        f"Уровень доверия: {trust}. "
        + (checks_summary[0].upper() + checks_summary[1:] if checks_summary else "")
        + "."
    )
    params = decision.get("params") or {}
    caveats = params.get("caveats") or []
    statuses = check_statuses(checks)
    unknown = [name for name, state in statuses.items() if state == "unknown"]
    failed = [name for name, state in statuses.items() if state == "fail"]
    if caveats:
        caveat_text = "Оговорки по параметрам: " + ", ".join(map(str, caveats)) + "."
    elif unknown:
        caveat_text = (
            "Часть проверок не выполнена или не откалибрована; полнота оценки не подтверждена."
        )
    elif failed:
        caveat_text = "Есть непройденные проверки; требуется учитывать их результаты."
    else:
        caveat_text = "По проверкам замечаний нет."
    actions = {
        "accept_result": "принять результат",
        "tune_config": "повторить расчёт другим методом",
        "train_request": "подготовить запрос на дообучение",
        "remeasure": "повторить измерение",
        "request_cst": "запросить расчёт CST",
        "escalate": "передать на рассмотрение инженеру",
    }
    action = actions.get(decision.get("action"), "дальнейший шаг не указан")
    outcome = decision.get("outcome")
    outcome_text = {
        "accepted": "Инженер принял предложение",
        "rejected": "Инженер отклонил предложение",
        "pending": "Предложение ожидает решения инженера",
    }.get(outcome, "Решение инженера не указано")
    next_step = f"{outcome_text}: {action}."
    if decision.get("fallback") is True:
        next_step += " Предложение сформировано по резервному правилу."
    return {
        "title": [title, f"Результаты анализа объекта «{obj}»"],
        "what_computed": [computed],
        "trust_summary": [summary],
        "unreliable_and_caveats": [caveat_text],
        "decision_and_next_step": [next_step],
    }


def generate_report(
    context: dict[str, Any],
    audience: Literal["engineer", "customer"],
    settings: Settings,
    trace: Trace | None = None,
) -> dict[str, Any]:
    """Сформировать отчёт из известных фактов; LLM выбирает готовые формулировки."""
    if audience not in ("engineer", "customer"):
        raise ValueError("Неизвестный получатель отчёта")
    candidates = _report_candidates(context, audience)
    selected = {field: 0 for field in REPORT_FIELDS}
    fallback = True
    try:
        prompt = (PROMPTS / "report_system.txt").read_text(encoding="utf-8")
        _emit(trace, "llm_request", "Запрос к LLM API", model=settings.llm_model or "")
        raw = _call_llm(
            prompt, {"audience": audience, "candidates": candidates}, settings, trace
        )
        _emit(
            trace,
            "llm_response",
            "Ответ LLM получен",
            text=raw[:MAX_TRACE_TEXT],
            characters=len(raw),
        )
        choices = _parse_json(raw)
        if set(choices) != set(REPORT_FIELDS) or any(
            isinstance(choices[field], bool)
            or not isinstance(choices[field], int)
            or not 0 <= choices[field] < len(candidates[field])
            for field in REPORT_FIELDS
        ):
            raise LLMResponseError("Некорректные индексы формулировок отчёта")
        selected = choices
        fallback = False
        _emit(trace, "validated", "Выбранные формулировки приняты серверными правилами")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        logger.info("LLM недоступна или вернула некорректный отчёт; используется шаблон")
        _emit(
            trace,
            "fallback",
            "Использован шаблон отчёта",
            reason=(str(exc).strip() or "LLM недоступна")[:300],
        )
    return {
        **{field: candidates[field][selected[field]] for field in REPORT_FIELDS},
        "audience": audience,
        "fallback": fallback,
    }


def build_train_recipe(context: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Подготовить черновик finetune без запуска обучения и выдуманных диапазонов."""
    del settings  # Состав источников и параметров определяется фактами контекста.
    history = context.get("history") or []
    if not history:
        raise ValueError("Для черновика требуется результат расчёта")
    latest = history[-1]
    checks = latest.get("checks") or {}
    statuses = check_statuses(checks)
    failed = [name for name, state in statuses.items() if state == "fail"]
    version = context.get("version") or {}
    sources = [
        item["id"]
        for item in context.get("prev_versions", [])
        if "id" in item and any(name in item.get("failed", []) for name in failed)
    ]
    if version.get("id") is not None:
        sources.append(version["id"])
    out_of_range = (checks.get("ranges") or {}).get("out_of_range") or []
    if not isinstance(out_of_range, list) or not all(
        isinstance(item, str) for item in out_of_range
    ):
        out_of_range = []
    return {
        "mode": "finetune",
        "target_status": "draft",
        "base_model": latest.get("model"),
        "topology": version.get("topology"),
        "data_sources": sources,
        "ranges": {
            "out_of_range": out_of_range,
            "bounds": None,
            "guidance": "Диапазоны и пригодность источников определяет ML-специалист.",
        },
        "failed_checks": failed,
        "based_on": [f"run:{latest.get('run_id')}", *[f"check:{kind}" for kind in failed]],
        "reason": "Запрос подготовлен по результатам проверок; обучение не запущено.",
        "fallback": True,
    }
