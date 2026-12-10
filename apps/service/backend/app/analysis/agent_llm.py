"""Формулировка проверенной рекомендации через Yandex Cloud LLM."""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)


def explain(
    context: dict[str, Any], decision: dict[str, Any], settings: Settings
) -> dict[str, Any]:
    """Попросить LLM объяснить выбранное правило, сохранив серверное решение."""
    if not settings.llm_api_key or not settings.llm_model:
        return decision
    system = (
        "Ты помощник инженера СВЧ. Напиши короткое объяснение решения на русском, "
        "используя только переданные факты. Не выдумывай числа, проверки и причины. "
        "Верни JSON с единственным полем explanation."
    )
    payload = {
        "model": settings.llm_model,
        "temperature": 0,
        "max_tokens": 500,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(
                    {"context": context, "decision": decision}, ensure_ascii=False
                ),
            },
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Api-Key {settings.llm_api_key}",
    }
    if settings.llm_folder_id:
        headers["OpenAI-Project"] = settings.llm_folder_id
    request = urllib.request.Request(
        settings.llm_base_url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.llm_timeout_seconds) as response:
            body = json.load(response)
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if (
            not isinstance(parsed, dict)
            or set(parsed) != {"explanation"}
            or not isinstance(parsed["explanation"], str)
            or not parsed["explanation"].strip()
        ):
            raise ValueError("Некорректный ответ LLM")
        return {**decision, "explanation": parsed["explanation"].strip(), "fallback": False}
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        logger.warning(
            "LLM недоступна или вернула некорректный ответ; используется резервное правило"
        )
        return decision
