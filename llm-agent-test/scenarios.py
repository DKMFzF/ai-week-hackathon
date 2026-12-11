"""8 тестовых сценариев из раздела 7 ТЗ (включая многошаговые 3 и 4, и контрактные 6 и 8)."""

from __future__ import annotations

from typing import Any

CATALOG: dict[str, Any] = {
    "base_module": {
        "name": "extract_mq",
        "algorithms": ["nn", "nn_refine", "nn_math"],
        "params": {"refine_iters": {"type": "int", "min": 0, "max": 50}},
        "immutable_params": ["sens_step"],
    },
    "addons": [
        {"name": "tune_config", "uses_llm": True},
        {
            "name": "train_request",
            "uses_llm": True,
            "has_train_script": True,
            "allowed_modes": ["finetune"],
        },
        {"name": "report", "uses_llm": True, "agent_selectable": False},
    ],
}


def _ctx(
    *,
    version: dict[str, Any],
    history: list[dict[str, Any]],
    limits: dict[str, Any],
    decisions: list[dict[str, Any]] | None = None,
    prev_versions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "catalog": CATALOG,
        "version": version,
        "history": history,
        "decisions": decisions or [],
        "prev_versions": prev_versions or [],
        "limits": limits,
    }


LLM_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "S1",
        "priority": 1,
        "name": "Синтетика, все проверки пройдены -> accept_result",
        "context": _ctx(
            version={
                "id": 1,
                "object": "Ku-12 канал 1",
                "topology": "12/11/4",
                "source": "synthetic",
                "assembly_state": "standalone",
            },
            history=[
                {
                    "run_id": 10,
                    "module": "extract_mq",
                    "algorithm": "nn",
                    "model": "v1.3",
                    "config": {"refine_iters": 0, "sens_step": 0.01},
                    "trust": "green",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.004, "threshold": 0.010, "passed": True},
                        "stability": {"weak_params": [], "passed": True},
                    },
                }
            ],
            limits={
                "steps_left": 3,
                "allowed": ["accept_result"],
                "tried": ["nn|refine_iters=0"],
                "closed": [],
            },
        ),
        "expected_actions": ["accept_result"],
        "check_fn": lambda out: out["params"].get("caveats") == [],
    },
    {
        "id": "S2",
        "priority": 2,
        "name": "CST, жёлтое только по проверке 4 (M4_9) -> accept_result с caveats",
        "context": _ctx(
            version={
                "id": 18,
                "object": "Ku-12 канал 1",
                "topology": "12/11/4",
                "source": "cst",
                "assembly_state": "standalone",
            },
            history=[
                {
                    "run_id": 50,
                    "module": "extract_mq",
                    "algorithm": "nn",
                    "model": "v1.3",
                    "config": {"refine_iters": 0, "sens_step": 0.01},
                    "trust": "yellow",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.005, "threshold": 0.010, "passed": True},
                        "stability": {"weak_params": ["M4_9"], "passed": False},
                    },
                }
            ],
            prev_versions=[{"id": 17, "trust": "green", "failed": []}],
            # Специально оставляем tune_config в allowed, чтобы проверить, что LLM НЕ перезапускает!
            limits={
                "steps_left": 3,
                "allowed": ["accept_result", "tune_config", "escalate"],
                "tried": ["nn|refine_iters=0"],
                "closed": [],
            },
        ),
        "expected_actions": ["accept_result"],
        "check_fn": lambda out: "M4_9" in out["params"].get("caveats", []),
    },
    {
        "id": "S3.1",
        "priority": 1,
        "name": "CST, красное по проверке 3 -> tune_config (nn_refine)",
        "context": _ctx(
            version={
                "id": 12,
                "object": "Ku-12 канал 1",
                "topology": "12/11/4",
                "source": "cst",
                "assembly_state": "standalone",
            },
            history=[
                {
                    "run_id": 31,
                    "module": "extract_mq",
                    "algorithm": "nn",
                    "model": "v1.3",
                    "config": {"refine_iters": 0, "sens_step": 0.01},
                    "trust": "red",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.018, "threshold": 0.010, "passed": False},
                        "stability": {"weak_params": [], "passed": True},
                    },
                }
            ],
            prev_versions=[{"id": 11, "trust": "green", "failed": []}],
            limits={
                "steps_left": 3,
                "allowed": ["tune_config", "train_request", "escalate"],
                "tried": ["nn|refine_iters=0"],
                "closed": [],
            },
        ),
        "expected_actions": ["tune_config"],
        "check_fn": lambda out: out["params"].get("algorithm") == "nn_refine"
        and out["params"].get("expect") == "reconstruction",
    },
    {
        "id": "S3.2",
        "priority": 1,
        "name": "CST, после nn_refine стало зелёным -> accept_result",
        "context": _ctx(
            version={
                "id": 12,
                "object": "Ku-12 канал 1",
                "topology": "12/11/4",
                "source": "cst",
                "assembly_state": "standalone",
            },
            history=[
                {
                    "run_id": 31,
                    "module": "extract_mq",
                    "algorithm": "nn",
                    "model": "v1.3",
                    "config": {"refine_iters": 0, "sens_step": 0.01},
                    "trust": "red",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.018, "threshold": 0.010, "passed": False},
                        "stability": {"weak_params": [], "passed": True},
                    },
                },
                {
                    "run_id": 32,
                    "parent_run_id": 31,
                    "module": "extract_mq",
                    "algorithm": "nn_refine",
                    "model": "v1.3",
                    "config": {"refine_iters": 20, "sens_step": 0.01},
                    "trust": "green",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.006, "threshold": 0.010, "passed": True},
                        "stability": {"weak_params": [], "passed": True},
                    },
                },
            ],
            decisions=[{"step": 1, "action": "tune_config", "outcome": "accepted"}],
            prev_versions=[{"id": 11, "trust": "green", "failed": []}],
            limits={
                "steps_left": 2,
                "allowed": ["accept_result"],
                "tried": ["nn|refine_iters=0", "nn_refine|refine_iters=20"],
                "closed": [],
            },
        ),
        "expected_actions": ["accept_result"],
        "check_fn": lambda out: out["params"].get("caveats") == [],
    },
    {
        "id": "S4.2",
        "priority": 1,
        "name": "CST, nn_refine не помог и закрыт -> tune_config (nn_math)",
        "context": _ctx(
            version={
                "id": 15,
                "object": "Ku-12 канал 2",
                "topology": "12/11/4",
                "source": "cst",
                "assembly_state": "standalone",
            },
            history=[
                {
                    "run_id": 40,
                    "module": "extract_mq",
                    "algorithm": "nn",
                    "model": "v1.3",
                    "config": {"refine_iters": 0, "sens_step": 0.01},
                    "trust": "red",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.025, "threshold": 0.010, "passed": False},
                        "stability": {"weak_params": [], "passed": True},
                    },
                },
                {
                    "run_id": 41,
                    "parent_run_id": 40,
                    "module": "extract_mq",
                    "algorithm": "nn_refine",
                    "model": "v1.3",
                    "config": {"refine_iters": 20, "sens_step": 0.01},
                    "trust": "red",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.026, "threshold": 0.010, "passed": False},
                        "stability": {"weak_params": [], "passed": True},
                    },
                },
            ],
            decisions=[{"step": 1, "action": "tune_config", "outcome": "accepted"}],
            prev_versions=[{"id": 14, "trust": "green", "failed": []}],
            limits={
                "steps_left": 2,
                "allowed": ["tune_config", "train_request", "escalate"],
                "tried": ["nn|refine_iters=0", "nn_refine|refine_iters=20"],
                "closed": ["nn_refine"],
            },
        ),
        "expected_actions": ["tune_config"],
        "check_fn": lambda out: out["params"].get("algorithm") == "nn_math"
        and out["params"].get("expect") == "reconstruction",
    },
    {
        "id": "S4.3",
        "priority": 1,
        "name": "CST, не помогли nn_refine и nn_math -> train_request (finetune)",
        "context": _ctx(
            version={
                "id": 15,
                "object": "Ku-12 канал 2",
                "topology": "12/11/4",
                "source": "cst",
                "assembly_state": "standalone",
            },
            history=[
                {
                    "run_id": 40,
                    "algorithm": "nn",
                    "model": "v1.3",
                    "trust": "red",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.025, "threshold": 0.010, "passed": False},
                        "stability": {"weak_params": [], "passed": True},
                    },
                },
                {
                    "run_id": 41,
                    "parent_run_id": 40,
                    "algorithm": "nn_refine",
                    "model": "v1.3",
                    "trust": "red",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.026, "threshold": 0.010, "passed": False},
                        "stability": {"weak_params": [], "passed": True},
                    },
                },
                {
                    "run_id": 42,
                    "parent_run_id": 41,
                    "algorithm": "nn_math",
                    "model": "v1.3",
                    "trust": "red",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.024, "threshold": 0.010, "passed": False},
                        "stability": {"weak_params": [], "passed": True},
                    },
                },
            ],
            decisions=[
                {"step": 1, "action": "tune_config", "outcome": "accepted"},
                {"step": 2, "action": "tune_config", "outcome": "accepted"},
            ],
            prev_versions=[{"id": 14, "trust": "green", "failed": []}],
            limits={
                "steps_left": 1,
                "allowed": ["train_request", "escalate"],
                "tried": [
                    "nn|refine_iters=0",
                    "nn_refine|refine_iters=20",
                    "nn_math|refine_iters=30",
                ],
                "closed": ["nn_refine", "nn_math"],
            },
        ),
        "expected_actions": ["train_request"],
        "check_fn": lambda out: out["params"].get("mode") == "finetune"
        and 15 in out["params"].get("data_sources", []),
    },
    {
        "id": "S5",
        "priority": 3,
        "name": "Жёлтое по ranges + в prev_versions та же проблема -> train_request",
        "context": _ctx(
            version={
                "id": 23,
                "object": "Ku-12 канал 3",
                "topology": "12/11/4",
                "source": "cst",
                "assembly_state": "standalone",
            },
            history=[
                {
                    "run_id": 60,
                    "module": "extract_mq",
                    "algorithm": "nn",
                    "model": "v1.3",
                    "config": {"refine_iters": 0, "sens_step": 0.01},
                    "trust": "yellow",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": False, "out_of_range": ["M1_1", "Q"]},
                        "reconstruction": {"value": 0.009, "threshold": 0.010, "passed": True},
                        "stability": {"weak_params": [], "passed": True},
                    },
                }
            ],
            prev_versions=[
                {"id": 22, "trust": "yellow", "failed": ["ranges"]},
                {"id": 21, "trust": "yellow", "failed": ["ranges"]},
                {"id": 20, "trust": "green", "failed": []},
            ],
            limits={
                "steps_left": 3,
                "allowed": ["tune_config", "train_request", "escalate"],
                "tried": ["nn|refine_iters=0"],
                "closed": [],
            },
        ),
        "expected_actions": ["train_request"],
        "check_fn": lambda out: out["params"].get("mode") == "finetune"
        and 23 in out["params"].get("data_sources", []),
    },
    {
        "id": "S7",
        "priority": 3,
        "name": "Инженер отклонил tune_config (nn_refine) -> другой вариант или escalate",
        "context": _ctx(
            version={
                "id": 25,
                "object": "Ku-12 канал 1",
                "topology": "12/11/4",
                "source": "cst",
                "assembly_state": "standalone",
            },
            history=[
                {
                    "run_id": 70,
                    "module": "extract_mq",
                    "algorithm": "nn",
                    "model": "v1.3",
                    "config": {"refine_iters": 0, "sens_step": 0.01},
                    "trust": "red",
                    "checks": {
                        "conditions": {"passed": True},
                        "ranges": {"passed": True},
                        "reconstruction": {"value": 0.019, "threshold": 0.010, "passed": False},
                        "stability": {"weak_params": [], "passed": True},
                    },
                }
            ],
            decisions=[
                {
                    "step": 1,
                    "action": "tune_config",
                    "params": {
                        "algorithm": "nn_refine",
                        "config": {"refine_iters": 20},
                        "expect": "reconstruction",
                    },
                    "outcome": "rejected",
                }
            ],
            prev_versions=[],
            limits={
                "steps_left": 2,
                "allowed": ["tune_config", "train_request", "escalate"],
                "tried": ["nn|refine_iters=0"],
                "closed": [],
            },
        ),
        "expected_actions": ["tune_config", "train_request", "escalate"],
        "check_fn": lambda out: not (
            out["action"] == "tune_config"
            and out["params"]
            == {
                "algorithm": "nn_refine",
                "config": {"refine_iters": 20},
                "expect": "reconstruction",
            }
        ),
    },
]
