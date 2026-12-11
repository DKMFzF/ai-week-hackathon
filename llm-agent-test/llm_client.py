"""LLM-клиент платформы анализа СВЧ-фильтров (Кейс 2, MVP).

Не требует сторонних зависимостей (только стандартная библиотека Python).
Поддерживает Yandex Cloud OpenAI-compatible API (DeepSeek / YandexGPT).

Публичные функции для интеграции с бэкендом:
- decide_next_step(context) -> dict
- validate_agent_output(raw_text, context) -> tuple[bool, dict | None, str]
- fallback_decision(context, error_reason="") -> dict
- generate_report(report_context, audience="engineer") -> dict
- build_train_recipe(context) -> dict
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "build_train_recipe",
    "decide_next_step",
    "fallback_decision",
    "generate_report",
    "load_env",
    "validate_agent_output",
]

ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = ROOT / "prompts"

DEFAULT_BASE_URL = "https://llm.api.cloud.yandex.net/v1/chat/completions"
DEFAULT_TIMEOUT_S = 60
DEFAULT_MAX_TOKENS = 4096

FALLBACK_ALGO_ORDER: tuple[tuple[str, int], ...] = (
    ("nn", 0),
    ("nn_refine", 20),
    ("nn_math", 30),
)
REQUIRED_AGENT_FIELDS = ("action", "params", "explanation", "based_on")
REQUIRED_REPORT_FIELDS = (
    "title",
    "what_computed",
    "trust_summary",
    "unreliable_and_caveats",
    "decision_and_next_step",
)


def load_env(env_path: Path = ROOT / ".env") -> None:
    """Загружает переменные окружения из .env (без перезаписи уже заданных)."""
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


@lru_cache(maxsize=8)
def _load_prompt(filename: str) -> str:
    """Читает и кэширует системный промпт из папки prompts/."""
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8")


def _strip_json_fences(text: str | None) -> str:
    """Убирает markdown-обёртки ```json ... ``` и блоки <think>...</think>."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.S)
    return match.group(1).strip() if match else cleaned


def _call_llm(
    system_prompt: str,
    user_payload: dict[str, Any],
    *,
    timeout: int = DEFAULT_TIMEOUT_S,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Вызов Yandex Cloud Chat Completions API."""
    load_env()
    api_key = os.environ["YC_API_KEY"]
    model = os.environ["YC_MODEL"]
    folder_id = os.environ.get("YC_FOLDER_ID", "")
    base_url = os.environ.get("YC_BASE_URL", DEFAULT_BASE_URL)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Api-Key {api_key}",
    }
    if folder_id:
        headers["OpenAI-Project"] = folder_id

    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    content = body["choices"][0]["message"].get("content")
    if not content:
        raise ValueError("Empty content from LLM (possibly hit max_tokens during reasoning)")
    return content


def _failed_checks(run: dict[str, Any]) -> list[str]:
    checks = run.get("checks", {})
    return [name for name, data in checks.items() if not data.get("passed", True)]


def _is_rejected_same(
    decisions: list[dict[str, Any]], action: str, params: dict[str, Any]
) -> bool:
    return any(
        d.get("outcome") == "rejected"
        and d.get("action") == action
        and d.get("params") == params
        for d in decisions
    )


def validate_agent_output(
    raw_text: str, context: dict[str, Any]
) -> tuple[bool, dict[str, Any] | None, str]:
    """Проверка ответа LLM по 7 правилам защиты от зацикливания (раздел 6 ТЗ)."""
    try:
        parsed = json.loads(_strip_json_fences(raw_text))
    except json.JSONDecodeError as exc:
        return False, None, f"Invalid JSON: {exc}"

    if not isinstance(parsed, dict):
        return False, None, "Response root is not a JSON object"

    for field in REQUIRED_AGENT_FIELDS:
        if field not in parsed:
            return False, None, f"Missing required field: {field}"

    action = parsed["action"]
    params = parsed["params"]
    if not isinstance(params, dict):
        return False, None, "params must be a JSON object"
    if not isinstance(parsed["explanation"], str) or not parsed["explanation"].strip():
        return False, None, "explanation must be a non-empty string"
    if not isinstance(parsed["based_on"], list):
        return False, None, "based_on must be a list"

    limits = context["limits"]
    allowed = limits["allowed"]
    if action not in allowed:
        return False, None, f"Action '{action}' not in allowed={allowed}"

    history = context.get("history", [])
    if not history:
        return False, None, "Context history is empty"

    last_run = history[-1]
    trust = last_run["trust"]
    failed = _failed_checks(last_run)

    # Правило 5: зелёное -> только accept_result; принять можно при green или yellow по stability
    if trust == "green" and action != "accept_result":
        return False, None, "Green trust allows only accept_result"
    if action == "accept_result":
        if not (trust == "green" or (trust == "yellow" and failed == ["stability"])):
            return False, None, f"accept_result forbidden for trust={trust}, failed={failed}"
        if not isinstance(params.get("caveats"), list):
            return False, None, "accept_result requires list field params.caveats"

    # Правило 6: отклонённое инженером (action, params) повторно не предлагается
    if _is_rejected_same(context.get("decisions", []), action, params):
        return False, None, "Exact (action, params) was already rejected by engineer"

    # Правила 2, 4 и границы manifest.json для tune_config
    if action == "tune_config":
        algo = params.get("algorithm")
        cfg = params.get("config", {})
        expect = params.get("expect")
        valid_algos = context["catalog"]["base_module"]["algorithms"]
        if algo not in valid_algos:
            return False, None, f"Unknown algorithm: {algo}"
        if algo in limits.get("closed", []):
            return False, None, f"Algorithm '{algo}' is closed"
        if not isinstance(cfg, dict) or "refine_iters" not in cfg:
            return False, None, "tune_config requires config.refine_iters"
        if "sens_step" in cfg:
            return False, None, "Agent must not modify sens_step"
        iters = cfg["refine_iters"]
        if isinstance(iters, bool) or not isinstance(iters, int) or not (0 <= iters <= 50):
            return False, None, f"refine_iters out of range [0, 50]: {iters}"
        attempt_key = f"{algo}|refine_iters={iters}"
        if attempt_key in limits.get("tried", []):
            return False, None, f"Attempt '{attempt_key}' already in tried"
        if expect not in ("reconstruction", "ranges"):
            return False, None, f"Invalid expect: {expect}"

    # Проверки для train_request (всегда только finetune)
    if action == "train_request":
        if params.get("mode") != "finetune":
            return False, None, f"train_request mode must be 'finetune', got {params.get('mode')}"
        for req_field in ("data_sources", "ranges", "reason"):
            if req_field not in params:
                return False, None, f"train_request missing params.{req_field}"

    # Проверки для remeasure / request_cst / escalate
    if action in ("remeasure", "request_cst", "escalate"):
        if not params.get("reason"):
            return False, None, f"{action} requires non-empty params.reason"

    return True, parsed, ""


def fallback_decision(context: dict[str, Any], error_reason: str = "") -> dict[str, Any]:
    """Детерминированное резервное правило без LLM (раздел 4 ТЗ)."""
    last_run = context["history"][-1]
    trust = last_run["trust"]
    failed = _failed_checks(last_run)
    limits = context["limits"]
    allowed = limits["allowed"]
    closed = set(limits.get("closed", []))
    tried = set(limits.get("tried", []))

    # 1. Зелёное или жёлтое только по проверке 4 -> принять
    if trust == "green" or (trust == "yellow" and failed == ["stability"]):
        caveats = (
            last_run["checks"]["stability"].get("weak_params", [])
            if "stability" in failed
            else []
        )
        return {
            "action": "accept_result",
            "params": {"caveats": caveats},
            "explanation": "Резервное правило: доверие зелёное или замечание только по проверке stability.",
            "based_on": [f"run:{last_run['run_id']}"],
            "fallback": True,
            "fallback_reason": error_reason,
        }

    # 2. Красное или жёлтое по проверкам 2-3 и подбор разрешён -> следующий алгоритм по порядку
    if any(k in failed for k in ("ranges", "reconstruction")) and "tune_config" in allowed:
        expect = "reconstruction" if "reconstruction" in failed else "ranges"
        decisions = context.get("decisions", [])
        for algo, default_iters in FALLBACK_ALGO_ORDER:
            key = f"{algo}|refine_iters={default_iters}"
            cand_params = {
                "algorithm": algo,
                "config": {"refine_iters": default_iters},
                "expect": expect,
            }
            if (
                algo not in closed
                and key not in tried
                and not _is_rejected_same(decisions, "tune_config", cand_params)
            ):
                return {
                    "action": "tune_config",
                    "params": cand_params,
                    "explanation": (
                        f"Резервное правило: запускаем следующий незакрытый алгоритм "
                        f"{algo} для улучшения {expect}."
                    ),
                    "based_on": [f"run:{last_run['run_id']}", f"check:{expect}"],
                    "fallback": True,
                    "fallback_reason": error_reason,
                }

    # 3. Иначе -> передать инженеру
    return {
        "action": "escalate",
        "params": {"reason": "Резервное правило: автоматические варианты исчерпаны."},
        "explanation": "Резервное правило: доступных алгоритмов для подбора не осталось, передаём инженеру.",
        "based_on": [f"run:{last_run['run_id']}"],
        "fallback": True,
        "fallback_reason": error_reason,
    }


def decide_next_step(
    context: dict[str, Any],
    *,
    simulate_api_error: bool = False,
    simulate_raw_response: str | None = None,
) -> dict[str, Any]:
    """Главная функция LLM-агента: запрос к модели, валидация, fallback при сбое."""
    system_prompt = _load_prompt("agent_system.txt")

    try:
        if simulate_api_error:
            raise urllib.error.URLError("Simulated API outage")
        raw = (
            simulate_raw_response
            if simulate_raw_response is not None
            else _call_llm(system_prompt, context)
        )
    except Exception as exc:
        return fallback_decision(context, error_reason=f"API error: {exc}")

    ok, parsed, reason = validate_agent_output(raw, context)
    if not ok or parsed is None:
        return fallback_decision(context, error_reason=f"Validation failed: {reason}")

    parsed["fallback"] = False
    return parsed


def generate_report(
    report_context: dict[str, Any],
    audience: Literal["engineer", "customer"] = "engineer",
) -> dict[str, Any]:
    """Надстройка «Отчёт» (инженер или заказчик)."""
    if audience not in ("engineer", "customer"):
        raise ValueError(f"Unsupported audience: {audience}")

    system_prompt = _load_prompt("report_system.txt")
    raw = _call_llm(system_prompt, {**report_context, "audience": audience})
    parsed = json.loads(_strip_json_fences(raw))

    missing = [f for f in REQUIRED_REPORT_FIELDS if f not in parsed]
    if missing:
        raise ValueError(f"Report missing required fields: {missing}")
    return parsed


def build_train_recipe(context: dict[str, Any]) -> dict[str, Any]:
    """Надстройка «Обучение модели» (всегда finetune -> draft)."""
    system_prompt = _load_prompt("train_recipe_system.txt")
    raw = _call_llm(system_prompt, context)
    parsed = json.loads(_strip_json_fences(raw))

    if parsed.get("mode") != "finetune":
        raise ValueError(f"Invalid train recipe mode: {parsed.get('mode')}")
    if parsed.get("target_status") != "draft":
        raise ValueError(f"Invalid target_status: {parsed.get('target_status')}")
    return parsed
