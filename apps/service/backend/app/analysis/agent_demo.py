"""Изолированные примеры сценариев; не создают запусков и решений платформы."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from app.analysis.agent_policy import recommendation

DIRECTORY = Path(__file__).with_name("demo_scenarios")


def scenarios() -> list[dict]:
    result = []
    for path in sorted(DIRECTORY.glob("scenario_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        result.append(
            {
                "id": data["scenario_id"],
                "title": data["title"],
                "expected_chain": data["expected_chain"],
            }
        )
    return result


def run_scenario(scenario_id: int) -> dict | None:
    if scenario_id not in range(1, 9):
        return None
    path = DIRECTORY / f"scenario_{scenario_id:02}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = data.get("steps") or [data]
    output = []
    for step in steps:
        context = copy.deepcopy(step["input"])
        if scenario_id == 6:
            decision = {
                "action": "stop_no_compatible_model",
                "explanation": "Для топологии нет принятой модели; LLM не вызывается.",
                "fallback": False,
            }
        else:
            limits = context["limits"]
            limits["algorithms"] = ["nn_refine", "nn_math"]
            limits["tried"] = [item.split("|", 1)[0] for item in limits.get("tried", [])]
            decision = recommendation(context)
            if decision["action"] == "tune_config":
                decision["params"]["config"] = {
                    "refine_iters": 20 if decision["params"]["algorithm"] == "nn_refine" else 30
                }
        output.append({"input": step["input"], "decision": decision})
    return {"id": scenario_id, "title": data["title"], "demonstration": True, "steps": output}
