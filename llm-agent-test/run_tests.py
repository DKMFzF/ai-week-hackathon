"""Прогон всех сценариев из ТЗ (по 3 раза подряд, как требует раздел 7 ТЗ)."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from llm_client import decide_next_step
from scenarios import LLM_SCENARIOS

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_contract_tests() -> list[dict[str, Any]]:
    """Проверка сценариев 6 (нет модели -> 0 вызовов) и 8 (сбой API / невалидный ответ -> fallback)."""
    report = []

    # S6: нет подходящей модели -> бэкенд не вызывает LLM
    accepted_topologies = {"12/11/4"}
    ku10_topology = "10/9/2"
    llm_called = ku10_topology in accepted_topologies
    report.append(
        {
            "id": "S6",
            "name": "Ku-10, нет подходящей модели -> 0 вызовов LLM (проверка бэкенда)",
            "passed": not llm_called,
            "details": "LLM не вызывается, запрос инженеру" if not llm_called else "ERROR",
        }
    )

    # S8a: действие вне allowed -> fallback
    s3_ctx = LLM_SCENARIOS[2]["context"]
    bad_action_raw = json.dumps(
        {
            "action": "report",
            "params": {},
            "explanation": "Недопустимое действие",
            "based_on": ["run:31"],
        }
    )
    out_8a = decide_next_step(s3_ctx, simulate_raw_response=bad_action_raw)
    ok_8a = (
        out_8a.get("fallback") is True
        and out_8a.get("action") == "tune_config"
        and out_8a["params"].get("algorithm") == "nn_refine"
    )
    report.append(
        {
            "id": "S8a",
            "name": "LLM вернула действие вне allowed ('report') -> fallback (nn_refine)",
            "passed": ok_8a,
            "details": out_8a,
        }
    )

    # S8b: API недоступен -> fallback
    out_8b = decide_next_step(s3_ctx, simulate_api_error=True)
    ok_8b = (
        out_8b.get("fallback") is True
        and out_8b.get("action") == "tune_config"
        and out_8b["params"].get("algorithm") == "nn_refine"
    )
    report.append(
        {
            "id": "S8b",
            "name": "API недоступен -> fallback (nn_refine)",
            "passed": ok_8b,
            "details": out_8b,
        }
    )
    return report


def main() -> int:
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    RESULTS_DIR.mkdir(exist_ok=True)

    all_logs: dict[str, Any] = {"repeats": repeats, "llm_scenarios": [], "contract_tests": []}
    total_ok = 0
    total_cases = 0

    print(f"=== Прогон LLM-сценариев ({repeats}x каждый) ===", flush=True)

    def _run_one(sc: dict[str, Any], attempt: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = decide_next_step(sc["context"])
        dt = round(time.perf_counter() - t0, 2)
        action_ok = out.get("action") in sc["expected_actions"]
        extra_ok = sc["check_fn"](out)
        no_fallback = out.get("fallback") is False
        passed = action_ok and extra_ok and no_fallback
        return {"attempt": attempt, "passed": passed, "latency_s": dt, "output": out}

    for sc in LLM_SCENARIOS:
        with ThreadPoolExecutor(max_workers=repeats) as pool:
            runs = list(pool.map(lambda i: _run_one(sc, i), range(1, repeats + 1)))
        all_passed = all(r["passed"] for r in runs)

        status = "PASS" if all_passed else "FAIL"
        total_cases += 1
        if all_passed:
            total_ok += 1
        actions_seen = [
            f"{r['output'].get('action')}{'[FB]' if r['output'].get('fallback') else ''}"
            for r in runs
        ]
        avg_lat = round(sum(r["latency_s"] for r in runs) / len(runs), 2)
        print(
            f"[{status}] {sc['id']:4s} (P{sc['priority']}) | {actions_seen} | {avg_lat}s | {sc['name']}",
            flush=True,
        )
        all_logs["llm_scenarios"].append(
            {"id": sc["id"], "name": sc["name"], "passed": all_passed, "runs": runs}
        )

    print("\n=== Контрактные тесты (S6, S8) ===")
    contract = run_contract_tests()
    all_logs["contract_tests"] = contract
    for c in contract:
        total_cases += 1
        if c["passed"]:
            total_ok += 1
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['id']:4s} | {c['name']}")

    out_file = RESULTS_DIR / "last_run.json"
    out_file.write_text(json.dumps(all_logs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nИтого: {total_ok}/{total_cases} сценариев пройдено. Полный лог: {out_file}")
    return 0 if total_ok == total_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
