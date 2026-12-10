"""Рекомендации и согласованные повторные запуски по версии."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from inspect import signature
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.agent.llm_client import build_train_recipe, decide_next_step, generate_report
from app.analysis.agent_context import build_context
from app.analysis.agent_demo import run_scenario, scenarios
from app.analysis.agent_policy import MAX_STEPS, RERUN_METHODS, recommendation
from app.analysis.ml import methods, ml_passport_applicable
from app.analysis.s2p import parse_s2p
from app.api.routes.objects import StoreDep
from app.api.routes.versions import _run_analysis
from app.core.config import get_settings
from app.core.errors import ServiceError
from app.storage import PlatformStore

logger = logging.getLogger(__name__)
router = APIRouter(tags=["agent"])


class DecisionInput(BaseModel):
    proposal_id: str
    outcome: Literal["accepted", "rejected"]


def _session(store: PlatformStore, version_id: str) -> dict:
    return store.agent_session(version_id) or {
        "version_id": version_id,
        "status": "idle",
        "steps": 0,
        "proposal": None,
        "decisions": [],
        "closed": [],
        "draft": None,
        # Журнал последнего вызова LLM: интерфейс показывает путь генерации.
        "generation": None,
        # Агент исчерпал варианты: повторный подбор даст то же действие.
        "exhausted": False,
    }


def _version(store: PlatformStore, version_id: str) -> dict:
    version = store.get_version(version_id)
    if version is None:
        raise ServiceError(404, "version_not_found", "Версия не найдена")
    return version


def _jobs(app) -> dict:
    if not hasattr(app.state, "agent_jobs"):
        app.state.agent_jobs = {}
    return app.state.agent_jobs


def _start_job(app, version_id: str, action: str) -> None:
    jobs = _jobs(app)
    if version_id in jobs and not jobs[version_id].done():
        raise ServiceError(409, "agent_busy", "Агент уже обрабатывает версию")
    task = asyncio.create_task(_work(app, version_id, action))
    jobs[version_id] = task
    task.add_done_callback(
        lambda completed: jobs.pop(version_id, None) if jobs.get(version_id) is completed else None
    )


def _busy(app, version_id: str) -> bool:
    job = _jobs(app).get(version_id)
    return job is not None and not job.done()


def _generation_slot(app) -> tuple[dict[str, dict], threading.Lock]:
    """Журналы пути генерации по версиям: общие для задания и WebSocket."""
    if not hasattr(app.state, "agent_generations"):
        app.state.agent_generations = {}
        app.state.agent_generations_lock = threading.Lock()
    return app.state.agent_generations, app.state.agent_generations_lock


def _generation_snapshot(app, version_id: str) -> dict | None:
    generations, lock = _generation_slot(app)
    with lock:
        value = generations.get(version_id)
        return json.loads(json.dumps(value)) if value else None


MAX_GENERATION_CHARS = 12000


def _start_generation(app, version_id: str, operation: str, source: str) -> Callable[[dict], None]:
    """Начать журнал генерации; этапы дополняются из потока вызова LLM."""
    generations, lock = _generation_slot(app)
    now = datetime.now(UTC).isoformat()
    with lock:
        generations[version_id] = {
            "status": "running",
            "operation": operation,
            "source": source,
            "started_at": now,
            "updated_at": now,
            "finished_at": None,
            "fallback": None,
            "reason": None,
            "model": None,
            # Живой текст модели: размышления и итоговый ответ.
            "reasoning": "",
            "text": "",
            "events": [],
        }

    def emit(event: dict) -> None:
        stamp = datetime.now(UTC).isoformat()
        stage = event.get("stage")
        with lock:
            current = generations.get(version_id)
            if current is None:
                return
            if stage == "llm_delta":
                key = "reasoning" if event.get("kind") == "reasoning" else "text"
                existing = current.get(key) or ""
                if len(existing) < MAX_GENERATION_CHARS:
                    delta = str(event.get("delta") or "")
                    current[key] = (existing + delta)[:MAX_GENERATION_CHARS]
                current["updated_at"] = stamp
                return
            if stage == "llm_request" and event.get("model"):
                current["model"] = event["model"]
            if stage == "fallback":
                current["reason"] = event.get("reason")
            current["events"].append({**event, "at": stamp})
            current["updated_at"] = stamp

    return emit


def _finish_generation(
    app, version_id: str, status: str, fallback: bool | None = None
) -> dict | None:
    """Завершить журнал и вернуть снимок для сохранения в сессии агента."""
    generations, lock = _generation_slot(app)
    now = datetime.now(UTC).isoformat()
    with lock:
        current = generations.get(version_id)
        if current is None:
            return None
        current.update(status=status, updated_at=now, finished_at=now)
        if fallback is not None:
            current["fallback"] = fallback
        return json.loads(json.dumps(current))


def _decide(context: dict, settings, trace: Callable[[dict], None] | None):
    """Вызвать генерацию с журналом, не ломая подмены функции в тестах."""
    try:
        accepts_trace = "trace" in signature(decide_next_step).parameters
    except (TypeError, ValueError):
        accepts_trace = False
    if accepts_trace:
        return decide_next_step(context, settings, trace=trace)
    return decide_next_step(context, settings)


def _auto_markers(app) -> dict[str, str]:
    if not hasattr(app.state, "agent_auto_markers"):
        app.state.agent_auto_markers = {}
    return app.state.agent_auto_markers


def _maybe_auto_recommend(app, store: PlatformStore, version_id: str) -> bool:
    """Запустить генерацию рекомендации без нажатия кнопки.

    Агент сам предлагает следующий шаг после завершённого цикла, а интерфейс
    получает этапы вызова LLM по WebSocket. Повтор для той же пары
    «расчёт + решения» не выполняется, чтобы сбой не расходовал лимит шагов.
    """
    state = _session(store, version_id)
    if (
        state["status"] != "complete"
        or state.get("proposal")
        or state.get("exhausted")
        or state.get("customer_report")
    ):
        return False
    if state.get("steps", 0) >= MAX_STEPS:
        return False
    run = store.latest_run(version_id)
    if not run or run.get("status") != "done" or _busy(app, version_id):
        return False
    marker = f"{run['id']}:{len(state.get('decisions') or [])}:{state.get('steps', 0)}"
    markers = _auto_markers(app)
    if markers.get(version_id) == marker:
        return False
    try:
        _start_job(app, version_id, "recommend")
    except ServiceError:
        return False
    markers[version_id] = marker
    state.update(
        status="processing",
        message="ИИ формирует рекомендацию",
        operation="recommend",
        intent="improve",
    )
    store.save_agent_session(version_id, state)
    return True


async def _work(app, version_id: str, action: str) -> None:
    store = app.state.store
    settings = get_settings()
    session = _session(store, version_id)
    pending_decision = None
    emit: Callable[[dict], None] | None = None
    generation_fallback: bool | None = None

    def ensure_generation(operation: str) -> Callable[[dict], None]:
        """Создать журнал перед первым вызовом LLM и записать постановку в очередь."""
        nonlocal emit
        if emit is None:
            emit = _start_generation(
                app, version_id, operation, session.get("intent") or "recommend"
            )
            emit(
                {
                    "stage": "queued",
                    "title": "Агент получил запрос на генерацию",
                    "operation": operation,
                }
            )
        return emit

    try:
        version = _version(store, version_id)
        if action == "calculate":
            decision = session["decisions"][-1]
            method = decision["params"]["algorithm"]
            available = {m["id"] for m in methods(settings) if m["available"]}
            if method not in available or method not in RERUN_METHODS:
                raise ValueError("Метод больше недоступен")
            path = store.read_s2p(version)
            parsed = await run_in_threadpool(parse_s2p, path)
            record = store.get_object(version["object_id"])
            if not record or not ml_passport_applicable(record, version.get("source")):
                raise ValueError("Метод не подходит по паспорту изделия")
            runs = store.list_runs(version_id)
            before = next((r for r in runs if r["id"] == decision["run_id"]), None)
            attempt_key = json.dumps(
                {"method": method, "config": decision["params"].get("config", {})},
                sort_keys=True,
                separators=(",", ":"),
            )
            after = next(
                (
                    r
                    for r in runs
                    if r.get("parent_run_id") == decision["run_id"]
                    and r.get("attempt_key") == attempt_key
                ),
                None,
            )
            if after is None:
                await _run_analysis(
                    store,
                    settings,
                    record,
                    version,
                    parsed,
                    method,
                    parent_run_id=decision["run_id"],
                    expect=decision["params"]["expect"],
                    attempt_key=attempt_key,
                )
                after = store.latest_run(version_id)
            if after:
                session["last_run_id"] = after["id"]
            # Если ожидаемая проверка не улучшилась, больше не предлагаем этот метод.
            if before and after and decision["params"]["expect"] == "reconstruction":

                def value(run):
                    analysis = store.read_analysis(run) or {}
                    return next(
                        (
                            c.get("value")
                            for c in analysis.get("checks", [])
                            if c.get("kind") == "reconstruction"
                        ),
                        None,
                    )

                old, new = value(before), value(after)
                if new is None or old is None or new >= old:
                    session["closed"].append(method)
            elif before and after and decision["params"]["expect"] == "ranges":
                analysis = store.read_analysis(after) or {}
                check = next(
                    (c for c in analysis.get("checks", []) if c.get("kind") == "ranges"), {}
                )
                if check.get("status") != "pass":
                    session["closed"].append(method)
            action = "recommend"
        if action == "recommend":
            run = store.latest_run(version_id)
            if not run or run["status"] != "done":
                session.update(
                    status="unavailable",
                    message=(run or {}).get("error_text") or "Нет завершённого расчёта",
                    proposal=None,
                )
            elif session["steps"] >= MAX_STEPS:
                context = build_context(store, version, session, settings)
                context["final_decision"] = {
                    "action": "escalate",
                    "params": {},
                    "outcome": "pending",
                    "fallback": True,
                }
                trace = ensure_generation("report_engineer")
                session["engineer_report"] = await run_in_threadpool(
                    generate_report, context, "engineer", settings, trace=trace
                )
                generation_fallback = session["engineer_report"].get("fallback")
                trace(
                    {
                        "stage": "complete",
                        "title": "Лимит шагов исчерпан: подготовлен итоговый отчёт",
                    }
                )
                session.update(
                    status="complete",
                    proposal=None,
                    message="Все решения приняты: агент исчерпал подбор и подготовил отчёт.",
                    exhausted=True,
                )
            else:
                context = build_context(store, version, session, settings)
                trace = ensure_generation("recommend")
                trace(
                    {
                        "stage": "context",
                        "title": "Контекст собран: история расчётов, решения и лимиты",
                        "runs": len(context.get("history") or []),
                        "decisions": len(context.get("decisions") or []),
                        "steps_left": context["limits"]["steps_left"],
                    }
                )
                # Резервируем вызов до обращения к LLM, чтобы рестарт не обошёл лимит.
                session["steps"] += 1
                store.save_agent_session(version_id, session)
                selected = await run_in_threadpool(_decide, context, settings, trace)
                # Повтор уже принятого или отклонённого действия не предлагаем:
                # иначе «Подобрать метод с ИИ» бесконечно возвращал бы то же самое.
                repeated = any(
                    item.get("action") == selected["action"]
                    and item.get("params") == selected["params"]
                    for item in session["decisions"]
                )
                if repeated:
                    # Новых вариантов нет: завершаем сессию как успешную и
                    # готовим итоговый отчёт, чтобы инженер мог скачать документ
                    # и перейти к отчёту для заказчика. Без этого поток
                    # останавливался на «требуется решение инженера».
                    try:
                        context = build_context(store, version, session, settings)
                        if session["decisions"]:
                            context["final_decision"] = session["decisions"][-1]
                        session["engineer_report"] = await run_in_threadpool(
                            generate_report, context, "engineer", settings, trace=trace
                        )
                        generation_fallback = session["engineer_report"].get("fallback")
                    except Exception:
                        logger.warning(
                            "Не удалось подготовить итоговый отчёт агента", exc_info=True
                        )
                    trace(
                        {
                            "stage": "complete",
                            "title": "Новых вариантов нет: подготовлен итоговый отчёт",
                        }
                    )
                    session.update(
                        status="complete",
                        proposal=None,
                        message=(
                            "Все решения приняты: новых вариантов нет, "
                            "агент подготовил итоговый отчёт."
                        ),
                        exhausted=True,
                    )
                else:
                    selected.update(id=f"proposal-{uuid4().hex}", run_id=run["id"])
                    pending_decision = {**selected, "outcome": "pending"}
                    trace(
                        {
                            "stage": "proposal",
                            "title": f"Рекомендация готова: {selected['action']}",
                            "action": selected["action"],
                            "explanation": selected["explanation"],
                            "fallback": bool(selected.get("fallback")),
                        }
                    )
                    generation_fallback = bool(selected.get("fallback"))
                    session.update(status="pending", proposal=selected, message=None)
        elif action in ("report_engineer", "report_customer"):
            context = build_context(store, version, session, settings)
            if session["decisions"]:
                context["final_decision"] = session["decisions"][-1]
            audience = "engineer" if action == "report_engineer" else "customer"
            if (
                audience == "engineer"
                and context.get("final_decision", {}).get("action") == "train_request"
            ):
                session["draft"] = build_train_recipe(context, settings)
            trace = ensure_generation(action)
            report = await run_in_threadpool(
                generate_report, context, audience, settings, trace=trace
            )
            generation_fallback = report.get("fallback")
            trace(
                {
                    "stage": "complete",
                    "title": "Отчёт сформирован",
                    "audience": audience,
                }
            )
            session[f"{audience}_report"] = report
            session.update(status="complete", message="Решение инженера сохранено")
        snapshot = _finish_generation(app, version_id, "done", generation_fallback)
        if snapshot is not None:
            session["generation"] = snapshot
        store.save_agent_session(version_id, session, decision=pending_decision)
    except Exception:
        logger.exception("Ошибка обработки рекомендации для версии %s", version_id)
        session.update(
            status="error", message="Не удалось обработать рекомендацию. Повторите попытку."
        )
        snapshot = _finish_generation(app, version_id, "failed")
        if snapshot is not None:
            session["generation"] = snapshot
        store.save_agent_session(version_id, session)


@router.get("/agent/demos")
def list_demos() -> list[dict]:
    return scenarios()


@router.get("/agent/demos/{scenario_id}")
def demo(scenario_id: int) -> dict:
    result = run_scenario(scenario_id)
    if result is None:
        raise ServiceError(404, "demo_not_found", "Сценарий не найден")
    return result


@router.get("/versions/{version_id}/agent")
def agent_state(version_id: str, store: StoreDep, request: Request) -> dict:
    _version(store, version_id)
    state = _session(store, version_id)
    # Пока задание выполняется, путь генерации ещё не сохранён в сессии.
    live = _generation_snapshot(request.app, version_id)
    if live is not None:
        state["generation"] = live
    return state


@router.post("/versions/{version_id}/agent/start")
@router.post("/versions/{version_id}/agent/suggest")
async def start_agent(
    version_id: str, store: StoreDep, request: Request,
    intent: Literal["recommend", "improve"] = "recommend",
) -> dict:
    _version(store, version_id)
    session = _session(store, version_id)
    if session["status"] == "pending" or (session["status"] == "complete" and intent != "improve"):
        return session
    # Агент уже перебрал варианты: новый подбор вернул бы то же действие и
    # только увеличил бы счётчик шагов, поэтому состояние отдаётся как есть.
    if session.get("exhausted"):
        return session
    if session["status"] == "processing" and version_id in _jobs(request.app):
        return session
    if session["steps"] >= MAX_STEPS and session["status"] != "processing":
        raise ServiceError(409, "agent_limit", "Лимит обращений агента исчерпан")
    operation = session.get("operation") if session["status"] == "processing" else None
    operation = (
        operation
        if operation in ("recommend", "calculate", "report_engineer", "report_customer")
        else "recommend"
    )
    if session["status"] != "processing":
        session["intent"] = intent
    _start_job(request.app, version_id, operation)
    session.update(status="processing", message="Подготовка рекомендации")
    session["operation"] = operation
    store.save_agent_session(version_id, session)
    return session


@router.post("/versions/{version_id}/agent/decision")
@router.post("/versions/{version_id}/agent/decide")
async def decide(
    version_id: str, payload: DecisionInput, store: StoreDep, request: Request
) -> dict:
    version = _version(store, version_id)
    session = _session(store, version_id)
    proposal = session.get("proposal")
    if session["status"] != "pending" or not proposal or proposal["id"] != payload.proposal_id:
        raise ServiceError(409, "proposal_stale", "Предложение уже обработано или устарело")
    if (store.latest_run(version_id) or {}).get("id") != proposal["run_id"]:
        raise ServiceError(409, "proposal_stale", "Расчёт изменился; обновите рекомендацию")
    decision = {
        **proposal,
        "outcome": payload.outcome,
        "decided_by": "engineer",
        "decided_at": datetime.now(UTC).isoformat(),
    }
    session["decisions"].append(decision)
    session["proposal"] = None
    if payload.outcome == "rejected":
        next_action = "recommend"
    elif proposal["action"] == "tune_config":
        next_action = "calculate"
    else:
        next_action = "report_engineer"
    # Если следующая рекомендация совпала бы с только что принятым действием,
    # повторный подбор бессмыслен: сессия помечается исчерпанной сразу, и кнопка
    # «Подобрать метод с ИИ» больше не появляется (частый случай — резервное правило).
    if next_action == "report_engineer":
        try:
            probe = {**session, "intent": "improve"}
            context = build_context(store, version, probe, get_settings())
            follow_up = recommendation(context)
        except Exception:
            # Ошибка подготовки контекста не должна отменять сохранённое решение.
            logger.warning("Не удалось проверить повтор рекомендации", exc_info=True)
            follow_up = None
        if (
            follow_up
            and follow_up["action"] == proposal["action"]
            and follow_up["params"] == proposal["params"]
        ):
            session["exhausted"] = True
    if next_action:
        _start_job(request.app, version_id, next_action)
        session["operation"] = next_action
        session.update(
            status="processing",
            message="Выполняется расчёт"
            if next_action == "calculate"
            else "Подготовка отчёта"
            if next_action == "report_engineer"
            else "Подготовка рекомендации",
        )
    else:
        session.update(status="complete", message="Решение инженера сохранено")
    store.save_agent_session(version_id, session, decision=decision)
    return session


@router.post("/versions/{version_id}/report")
async def customer_report(version_id: str, store: StoreDep, request: Request) -> dict:
    _version(store, version_id)
    session = _session(store, version_id)
    if session["status"] != "complete" or not session["decisions"]:
        raise ServiceError(409, "decision_required", "Сначала сохраните решение инженера")
    # Этап сохраняется в хранилище: готовый отчёт для заказчика не пересобирается
    # повторным вызовом, иначе перезагрузка страницы меняла бы состояние сессии.
    if session.get("customer_report"):
        return session
    _start_job(request.app, version_id, "report_customer")
    session["operation"] = "report_customer"
    session.update(status="processing", message="Подготовка отчёта для заказчика")
    store.save_agent_session(version_id, session)
    return session


@router.websocket("/versions/{version_id}/agent/ws")
async def agent_ws(websocket: WebSocket, version_id: str) -> None:
    settings = get_settings()
    origin = websocket.headers.get("origin")
    if not settings.is_allowed_origin(origin):
        await websocket.close(code=1008)
        return
    store = websocket.app.state.store
    if store.get_version(version_id) is None:
        await websocket.close(code=1008)
        return
    saved = _session(store, version_id)
    operation = saved.get("operation")
    if (
        saved["status"] == "processing"
        and not _busy(websocket.app, version_id)
        and operation in ("recommend", "calculate", "report_engineer", "report_customer")
    ):
        _start_job(websocket.app, version_id, operation)
    await websocket.accept()
    previous = None
    try:
        while True:
            state = _session(store, version_id)
            live = _generation_snapshot(websocket.app, version_id)
            if live is not None:
                state["generation"] = live
            if state != previous:
                await websocket.send_json({"type": "agent.state", "state": state})
                previous = state
                # Агент рекомендует сам: вызов LLM запускается до нажатия кнопки,
                # а путь генерации приходит клиенту следующими событиями agent.state.
                if _maybe_auto_recommend(websocket.app, store, version_id):
                    previous = None
            try:
                # Короткий тайм-аут: живой текст модели передаётся чаще, чем раз в секунду.
                message = await asyncio.wait_for(websocket.receive_text(), timeout=0.3)
                if message == "ping":
                    await websocket.send_json({"type": "pong"})
            except TimeoutError:
                pass
    except WebSocketDisconnect:
        return
