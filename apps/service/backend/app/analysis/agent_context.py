"""Сборка контекста агента из сохранённых данных платформы."""

from __future__ import annotations

from typing import Any

from app.analysis.agent_policy import CHECKS, MAX_STEPS, MAX_TUNES, RERUN_METHODS
from app.analysis.ml import methods, ml_passport_applicable
from app.core.config import Settings
from app.storage import PlatformStore


def _checks(analysis: dict[str, Any] | None) -> dict[str, Any]:
    if not analysis:
        return {
            key: {
                "status": "unknown",
                "passed": None,
                "reason": "Проверка не выполнена или нет данных.",
            }
            for key in CHECKS
        }
    raw = (analysis.get("ml_result") or {}).get("checks") or analysis.get("checks") or []
    result = {}
    for check in raw:
        status = check.get("status", "unknown")
        details = check.get("details") or {}
        reason = details.get("reason", check.get("reason"))
        if not isinstance(reason, str) or not reason.strip():
            reason = (
                "Проверка не выполнена или нет данных."
                if status == "unknown"
                else "Расчётный модуль не передал пояснение."
            )
        result[check["kind"]] = {
            "status": status,
            "passed": {"pass": True, "fail": False}.get(status),
            "value": check.get("value"),
            "threshold": check.get("threshold"),
            "reason": reason,
            **{key: details[key] for key in ("out_of_range", "weak_params") if key in details},
        }
    for key in CHECKS:
        result.setdefault(
            key,
            {
                "status": "unknown",
                "passed": None,
                "reason": "Проверка не выполнена или нет данных.",
            },
        )
    return result


def build_context(
    store: PlatformStore, version: dict[str, Any], session: dict[str, Any], settings: Settings
) -> dict[str, Any]:
    obj = store.get_object(version["object_id"])
    runs = store.list_runs(version["id"])
    history = []
    for run in runs:
        analysis = store.read_analysis(run)
        details = (analysis or {}).get("ml_result") or {}
        history.append(
            {
                "run_id": run["id"],
                "algorithm": run["model"],
                "status": run["status"],
                "model": details.get("method"),
                "config": (details.get("diagnostics") or {}).get("options", {}),
                "trust": run.get("trust"),
                "trust_reason": run.get("trust_reason"),
                "checks": _checks(analysis),
                "error": run.get("error_text"),
            }
        )
    previous = []
    for item in store.list_versions(version["object_id"]):
        if item["id"] == version["id"]:
            break
        old_run = store.latest_run(item["id"])
        if old_run:
            checks = _checks(store.read_analysis(old_run))
            previous.append(
                {
                    "id": item["id"],
                    "trust": old_run.get("trust"),
                    "failed": [key for key, check in checks.items() if check["status"] == "fail"],
                }
            )
    available = [item for item in methods(settings) if item["available"]]
    # JAX M2/M4s доступны при наличии их весов и зависимостей; настройки задаёт сервер.
    preferred = (
        ("jax_m2", "jax_m4s", "jax_m3", "jax_m4", "jax_m2a")
        if runs and runs[-1]["model"].startswith("jax_")
        else RERUN_METHODS
    )
    candidates = (
        [m for m in preferred if any(item["id"] == m for item in available)]
        if obj and ml_passport_applicable(obj, version.get("source"))
        else []
    )
    tried = [run["model"] for run in runs]
    decisions = session.get("decisions", [])
    tried.extend(
        d.get("params", {}).get("algorithm")
        for d in decisions
        if d.get("outcome") == "accepted"
        and d.get("action") == "tune_config"
        and d.get("params", {}).get("algorithm")
    )
    tunes = sum(
        d.get("outcome") == "accepted" and d.get("action") == "tune_config" for d in decisions
    )
    allowed = ["accept_result", "escalate"]
    if tunes < MAX_TUNES and candidates and version.get("source") in ("cst", "synthetic"):
        allowed.append("tune_config")
    if version.get("source") == "bench":
        allowed.extend(["remeasure", "request_cst"])
    else:
        allowed.append("train_request")
    return {
        "schema_version": "1.0",
        "catalog": {
            "base_module": {"name": "extract_mq", "algorithms": candidates},
            "methods": available,
        },
        "version": {
            "id": version["id"],
            "object": obj["name"],
            "topology": obj.get("topology"),
            "source": version.get("source"),
            "assembly_state": version.get("assembly_state"),
        },
        "history": history,
        "decisions": decisions,
        "prev_versions": previous[-3:],
        "limits": {
            "intent": session.get("intent", "recommend"),
            "steps_left": max(0, MAX_STEPS - session.get("steps", 0)),
            "allowed": allowed,
            "algorithms": candidates,
            "tried": tried,
            "closed": session.get("closed", []),
        },
    }
