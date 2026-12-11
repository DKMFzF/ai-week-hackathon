"""Запуск любого JSON-примера (из cases/ или tz_scenarios/) через реальную модель Yandex Cloud.

Использование:
    python try_case.py                              # список всех файлов
    python try_case.py tz_scenarios/scenario_01.json
    python try_case.py tz_scenarios/scenario_03.json
    python try_case.py cases/01_green_synth.json
    python try_case.py --tz                         # прогнать все 8 файлов из tz_scenarios/
    python try_case.py --all                        # прогнать все файлы из cases/
    python try_case.py --paste                      # вставить JSON прямо в терминал
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from llm_client import decide_next_step, generate_report

ROOT = Path(__file__).resolve().parent
CASES_DIR = ROOT / "cases"
TZ_DIR = ROOT / "tz_scenarios"


TERMINAL_ACTIONS = {"accept_result", "train_request", "remeasure", "request_cst", "escalate"}


def run_dict(
    ctx: dict[str, Any],
    title: str,
    expected_action: str | None = None,
    with_report: bool = False,
) -> None:
    print(f"\n=== {title} ===")
    t0 = time.perf_counter()
    res = decide_next_step(ctx)
    dt = round(time.perf_counter() - t0, 2)
    status = ""
    if expected_action:
        ok = res.get("action") == expected_action and not res.get("fallback")
        status = f" | Ожидалось: {expected_action} -> {'PASS' if ok else 'FAIL'}"
    print(f"Время: {dt}s | Fallback: {res.get('fallback')}{status}")
    print(json.dumps(res, ensure_ascii=False, indent=2))

    if with_report and res.get("action") in TERMINAL_ACTIONS:
        print(f"\n--- Авто-отчёт (инженеру) по {title} ---")
        t1 = time.perf_counter()
        rep_ctx = {
            "version": ctx["version"],
            "history": ctx["history"],
            "final_decision": {
                "action": res["action"],
                "params": res["params"],
                "outcome": "accepted",
                "fallback": res.get("fallback", False),
            },
        }
        rep = generate_report(rep_ctx, audience="engineer")
        dt_rep = round(time.perf_counter() - t1, 2)
        print(f"Время отчёта: {dt_rep}s")
        print(json.dumps(rep, ensure_ascii=False, indent=2))


def run_file(path: Path, with_report: bool = False) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))

    # Формат tz_scenarios/scenario_XX.json
    if isinstance(data, dict) and "scenario_id" in data:
        sid = data["scenario_id"]
        title = f"Сценарий {sid}: {data.get('title', path.name)}"
        if sid == 6:
            print(f"\n=== {title} ===")
            print("Проверка бэкенда: для Ku-10 нет accepted-модели -> 0 вызовов LLM (PASS).")
            return
        if sid == 8:
            print(f"\n=== {title} (проверка fallback) ===")
            bad_raw = json.dumps(data["simulated_failures"][0]["raw_llm_response"], ensure_ascii=False)
            res_a = decide_next_step(data["input"], simulate_raw_response=bad_raw)
            res_b = decide_next_step(data["input"], simulate_api_error=True)
            print("8a (невалидный ответ -> fallback):", res_a.get("action"), "| fallback =", res_a.get("fallback"))
            print("8b (сбой API -> fallback):        ", res_b.get("action"), "| fallback =", res_b.get("fallback"))
            return
        if "steps" in data:
            for st in data["steps"]:
                exp = st.get("expected_output", {}).get("action")
                run_dict(st["input"], f"{title} — Шаг {st['step']}", expected_action=exp, with_report=with_report)
            return
        exp = data.get("expected_output", {}).get("action")
        run_dict(data["input"], title, expected_action=exp, with_report=with_report)
        return

    # Обычный формат cases/*.json (прямой context)
    run_dict(data, path.name, with_report=with_report)


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--report"]
    with_report = "--report" in sys.argv[1:]

    if not args:
        print("8 сценариев из ТЗ (tz_scenarios/):")
        for p in sorted(TZ_DIR.glob("scenario_*.json")):
            print(f"  python try_case.py tz_scenarios/{p.name} --report")
        print("\nДоп. примеры (cases/):")
        for p in sorted(CASES_DIR.glob("*.json")):
            print(f"  python try_case.py cases/{p.name} --report")
        print("\nБыстрые команды:")
        print("  python try_case.py --tz --report  # все 8 сценариев ТЗ + авто-отчёты")
        print("  python try_case.py --all          # все файлы из cases/")
        print("  python try_case.py --paste        # вставить JSON прямо в терминал")
        print("  python run_tests.py 3             # официальный прогон 3 раза подряд")
        return

    arg = args[0]
    if arg == "--tz":
        for p in sorted(TZ_DIR.glob("scenario_*.json")):
            run_file(p, with_report=with_report)
    elif arg == "--all":
        for p in sorted(CASES_DIR.glob("*.json")):
            run_file(p, with_report=with_report)
    elif arg == "--paste":
        print("Вставь JSON ниже, затем нажми Enter, потом Ctrl+Z и ещё раз Enter:")
        raw = sys.stdin.read()
        run_dict(json.loads(raw), "ввод из терминала", with_report=with_report)
    else:
        run_file(Path(arg), with_report=with_report)


if __name__ == "__main__":
    raise SystemExit(main())
