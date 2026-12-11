"""Генерация отчётов для ключевых сценариев ТЗ (S1, S2 eng/cust, S3, S4, S8 fallback)."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from llm_client import generate_report
from scenarios import LLM_SCENARIOS

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _by_id(sid: str) -> dict[str, Any]:
    for s in LLM_SCENARIOS:
        if s["id"] == sid:
            return s["context"]
    raise KeyError(sid)


def build_report_cases() -> list[dict[str, Any]]:
    s1 = _by_id("S1")
    s2 = _by_id("S2")
    s3_2 = _by_id("S3.2")
    s4_3 = _by_id("S4.3")
    s3_1 = _by_id("S3.1")

    return [
        {
            "id": "R_S1_eng",
            "title": "Сценарий 1 (зелёный, синтетика) — инженер",
            "audience": "engineer",
            "context": {
                "version": s1["version"],
                "history": s1["history"],
                "final_decision": {
                    "action": "accept_result",
                    "params": {"caveats": []},
                    "outcome": "accepted",
                    "fallback": False,
                },
            },
        },
        {
            "id": "R_S2_eng",
            "title": "Сценарий 2 (жёлтый, M4_9) — инженер",
            "audience": "engineer",
            "context": {
                "version": s2["version"],
                "history": s2["history"],
                "final_decision": {
                    "action": "accept_result",
                    "params": {"caveats": ["M4_9"]},
                    "outcome": "accepted",
                    "fallback": False,
                },
            },
        },
        {
            "id": "R_S2_cust",
            "title": "Сценарий 2 (жёлтый, M4_9) — ЗАКАЗЧИК",
            "audience": "customer",
            "context": {
                "version": s2["version"],
                "history": s2["history"],
                "final_decision": {
                    "action": "accept_result",
                    "params": {"caveats": ["M4_9"]},
                    "outcome": "accepted",
                    "fallback": False,
                },
            },
        },
        {
            "id": "R_S3_eng",
            "title": "Сценарий 3 (было 0.018 -> стало 0.006 после nn_refine) — инженер",
            "audience": "engineer",
            "context": {
                "version": s3_2["version"],
                "history": s3_2["history"],
                "final_decision": {
                    "action": "accept_result",
                    "params": {"caveats": []},
                    "outcome": "accepted",
                    "fallback": False,
                },
            },
        },
        {
            "id": "R_S4_eng",
            "title": "Сценарий 4 (уточнения не помогли -> train_request) — инженер",
            "audience": "engineer",
            "context": {
                "version": s4_3["version"],
                "history": s4_3["history"],
                "final_decision": {
                    "action": "train_request",
                    "params": {
                        "mode": "finetune",
                        "data_sources": [15],
                        "ranges": "keep_current",
                        "reason": "Ошибка восстановления 0.025/0.026/0.024 выше порога 0.010 на всех алгоритмах.",
                    },
                    "outcome": "accepted",
                    "fallback": False,
                },
            },
        },
        {
            "id": "R_S8_fallback_eng",
            "title": "Сценарий 8 (сбой API, fallback=true -> escalate) — инженер",
            "audience": "engineer",
            "context": {
                "version": s3_1["version"],
                "history": s3_1["history"],
                "final_decision": {
                    "action": "escalate",
                    "params": {"reason": "Резервное правило: API LLM недоступен."},
                    "outcome": "accepted",
                    "fallback": True,
                },
            },
        },
    ]


def _run_one(case: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = generate_report(case["context"], audience=case["audience"])
    dt = round(time.perf_counter() - t0, 2)
    return {"id": case["id"], "title": case["title"], "audience": case["audience"], "latency_s": dt, "report": out}


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    cases = build_report_cases()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(_run_one, cases))

    for r in results:
        print(f"\n================ {r['title']} ({r['latency_s']}s) ================", flush=True)
        print(json.dumps(r["report"], ensure_ascii=False, indent=2), flush=True)

    out_file = RESULTS_DIR / "reports_demo.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nГотово! Все 6 отчётов сохранены в: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
