"""Самостоятельный запуск надстроек «Отчёт» и «Обучение модели» на любом JSON-файле.

Примеры запуска:
    python try_addons.py report cases/report_example.json engineer
    python try_addons.py report cases/report_example.json customer
    python try_addons.py train cases/train_example.json
    python try_addons.py --all
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from llm_client import build_train_recipe, generate_report

CASES_DIR = Path(__file__).resolve().parent / "cases"


def _read_ctx(arg: str) -> tuple[dict, str]:
    if arg == "--paste":
        print("Вставь JSON ниже, затем нажми Enter, потом Ctrl+Z и ещё раз Enter:")
        return json.loads(sys.stdin.read()), "ввод из терминала"
    p = Path(arg)
    return json.loads(p.read_text(encoding="utf-8")), p.name


def run_report(arg: str, audience: str) -> None:
    ctx, name = _read_ctx(arg)
    print(f"\n=== ОТЧЁТ ({audience}) по {name} ===")
    t0 = time.perf_counter()
    res = generate_report(ctx, audience=audience)
    dt = round(time.perf_counter() - t0, 2)
    print(f"Время: {dt}s")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def run_train(arg: str) -> None:
    ctx, name = _read_ctx(arg)
    print(f"\n=== РЕЦЕПТ ОБУЧЕНИЯ по {name} ===")
    t0 = time.perf_counter()
    res = build_train_recipe(ctx)
    dt = round(time.perf_counter() - t0, 2)
    print(f"Время: {dt}s")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main() -> None:
    if len(sys.argv) < 2:
        print("Как запускать:")
        print("  python try_addons.py report cases/report_example.json engineer")
        print("  python try_addons.py report cases/report_example.json customer")
        print("  python try_addons.py report --paste engineer")
        print("  python try_addons.py train  cases/train_example.json")
        print("  python try_addons.py train  --paste")
        print("  python try_addons.py --all")
        return

    cmd = sys.argv[1]
    if cmd == "--all":
        run_report(str(CASES_DIR / "report_example.json"), "engineer")
        run_report(str(CASES_DIR / "report_example.json"), "customer")
        run_train(str(CASES_DIR / "train_example.json"))
    elif cmd == "report":
        arg = sys.argv[2] if len(sys.argv) > 2 else str(CASES_DIR / "report_example.json")
        audience = sys.argv[3] if len(sys.argv) > 3 else "engineer"
        run_report(arg, audience)
    elif cmd == "train":
        arg = sys.argv[2] if len(sys.argv) > 2 else str(CASES_DIR / "train_example.json")
        run_train(arg)
    else:
        print(f"Неизвестная команда: {cmd}. Используй: report | train | --all")


if __name__ == "__main__":
    main()
