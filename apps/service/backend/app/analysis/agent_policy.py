"""Правила выбора рекомендаций и ограничения цикла агента."""

from __future__ import annotations

from typing import Any

CHECKS = ("conditions", "ranges", "reconstruction", "stability")
CHECK_LABELS = {
    "conditions": "условий применимости",
    "ranges": "диапазонов параметров",
    "reconstruction": "восстановления графика отклика",
    "stability": "устойчивости матрицы и добротности",
}
METHOD_LABELS = {
    "static-m12-v1": "статический расчёт",
    "cnn": "нейросеть (cnn)",
    "cnn_trf": "нейросеть с локальным уточнением (cnn_trf)",
    "cnn_trf_upload": "нейросеть с уточнением TRF (CNN-TRF)",
    "trf": "многостартовая оптимизация (trf)",
    "jax_m1": "быстрая нейросеть (jax_m1)",
    "jax_m2": "нейросеть с уточнением (jax_m2)",
    "jax_m4s": "нейросеть с гомотопией (jax_m4s)",
    "jax_q": "квантовая голова с уточнением (Q)",
    "jax_qc": "классическая голова с уточнением (Qc)",
}
MAX_STEPS = 3
MAX_TUNES = 2
RERUN_METHODS = ("jax_m4s", "jax_m2", "cnn_trf_upload", "jax_q", "jax_qc")


def eligible_methods(context: dict[str, Any]) -> list[str]:
    limits = context["limits"]
    tried = limits.get("tried", [])
    closed = limits.get("closed", [])
    rejected = context.get("decisions", [])
    return [
        name
        for name in limits.get("algorithms", [])
        if name not in tried
        and name not in closed
        and not any(
            d.get("outcome") == "rejected"
            and d.get("action") == "tune_config"
            and d.get("params", {}).get("algorithm") == name
            for d in rejected
        )
    ]


def check_statuses(checks: dict[str, Any]) -> dict[str, str]:
    """Три состояния проверки сохраняются, включая отсутствующую проверку."""
    statuses = {}
    for kind in CHECKS:
        item = checks.get(kind) or {}
        status = item.get("status")
        if status not in ("pass", "fail", "unknown"):
            status = {True: "pass", False: "fail", None: "unknown"}.get(
                item.get("passed"), "unknown"
            )
        statuses[kind] = status
    return statuses


def recommendation(context: dict[str, Any]) -> dict[str, Any]:
    """Выбрать одно разрешённое действие на основании проверяемых фактов."""
    run = context["history"][-1]
    checks = run["checks"]
    status = check_statuses(checks)
    failed = [kind for kind in CHECKS if status[kind] == "fail"]
    unknown = [kind for kind in CHECKS if status[kind] == "unknown"]
    limits = context["limits"]
    rejected = context.get("decisions", [])
    based = [f"run:{run['run_id']}", *[f"check:{key}" for key in CHECKS]]
    action, params = "escalate", {"reason": "Недостаточно данных для безопасного выбора"}
    explanation = "Требуется рассмотрение инженером."
    if not unknown and not failed:
        candidate = next(iter(eligible_methods(context)), None)
        if (
            limits.get("intent") == "improve"
            and "tune_config" in limits["allowed"]
            and candidate
            and checks["reconstruction"].get("value") is not None
        ):
            action = "tune_config"
            params = {"algorithm": candidate, "config": {}, "expect": "reconstruction"}
            label = METHOD_LABELS.get(candidate, candidate)
            explanation = (
                "Все проверки пройдены. Для сравнения предлагается повторить расчёт "
                f"({label}); улучшение не гарантировано."
            )
        else:
            action, params = "accept_result", {"caveats": []}
            explanation = "Все четыре проверки пройдены; результат можно принять."
            if "предварительные критерии" in (run.get("trust_reason") or ""):
                params = {"caveats": ["Пороги предварительные и не откалиброваны инженером"]}
                explanation = (
                    "Все четыре проверки пройдены по предварительным критериям; "
                    "требуется инженерная оценка."
                )
    elif not unknown and failed == ["stability"] and checks["stability"].get("weak_params"):
        action = "accept_result"
        params = {"caveats": checks["stability"]["weak_params"]}
        explanation = "Проверка устойчивости выявила слабые параметры; результат требует оговорки."
    elif status["conditions"] == "pass" and any(k in failed for k in ("ranges", "reconstruction")):
        expect = next(k for k in ("ranges", "reconstruction") if k in failed)
        repeated = any(
            expect in item.get("failed", []) for item in context.get("prev_versions", [])
        )
        candidate = next(iter(eligible_methods(context)), None)
        expect_label = CHECK_LABELS.get(expect, expect)
        if (
            repeated
            and context["version"].get("source") != "bench"
            and "train_request" in limits["allowed"]
        ):
            action, params = (
                "train_request",
                {"mode": "finetune", "reason": f"Повторяется ошибка проверки {expect_label}"},
            )
            explanation = (
                f"Проверка {expect_label} не пройдена и в предыдущих версиях — "
                "рекомендуется дообучение модели."
            )
            based += [
                f"prev_versions:{v['id']}"
                for v in context["prev_versions"]
                if expect in v.get("failed", [])
            ]
        elif candidate and "tune_config" in limits["allowed"]:
            action, params = (
                "tune_config",
                {"algorithm": candidate, "config": {}, "expect": expect},
            )
            cand_label = METHOD_LABELS.get(candidate, candidate)
            explanation = (
                f"Проверка {expect_label} не пройдена; "
                f"предлагается повторить расчёт ({cand_label})."
            )
        elif context["version"].get("source") == "bench" and "remeasure" in limits["allowed"]:
            action, params = (
                "remeasure",
                {"reason": "Расчёт не прошёл проверку; требуется повторный замер."},
            )
            explanation = "Для стендовых данных предлагается повторить измерение."
        elif "train_request" in limits["allowed"]:
            action, params = (
                "train_request",
                {"mode": "finetune", "reason": f"Не пройдена проверка {expect_label}"},
            )
            explanation = (
                f"Проверка {expect_label} не пройдена; доступные варианты подбора исчерпаны, "
                "рекомендуется дообучение."
            )
    elif unknown:
        unknown_labels = ", ".join(CHECK_LABELS.get(k, k) for k in unknown)
        explanation = f"Не все проверки выполнены или откалиброваны ({unknown_labels})."
        params = {"reason": explanation}
    if action not in limits["allowed"] or any(
        item.get("outcome") == "rejected"
        and item.get("action") == action
        and item.get("params") == params
        for item in rejected
    ):
        action, params = "escalate", {"reason": "Доступные варианты исчерпаны"}
        explanation = "Доступные варианты подбора исчерпаны; можно подтвердить текущий результат."
    return {
        "action": action,
        "params": params,
        "explanation": explanation,
        "based_on": based,
        "fallback": True,
    }
