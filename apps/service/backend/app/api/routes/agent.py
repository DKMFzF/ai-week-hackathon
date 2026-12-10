"""Рекомендации и согласованные повторные запуски по версии."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.analysis.agent_context import build_context
from app.analysis.agent_llm import explain
from app.analysis.agent_policy import MAX_STEPS, recommendation
from app.analysis.ml import methods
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


async def _work(app, version_id: str, action: str) -> None:
    store = app.state.store
    settings = get_settings()
    session = _session(store, version_id)
    try:
        version = _version(store, version_id)
        if action == "calculate":
            decision = session["decisions"][-1]
            method = decision["params"]["algorithm"]
            available = {m["id"] for m in methods(settings) if m["available"]}
            if method not in available or method not in ("cnn_trf", "trf"):
                raise ValueError("Метод больше недоступен")
            path = store.root / version["s2p_path"]
            parsed = await run_in_threadpool(parse_s2p, path.read_bytes())
            record = store.get_object(version["object_id"])
            before = store.latest_run(version_id)
            await _run_analysis(store, settings, record, version, parsed, method)
            after = store.latest_run(version_id)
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
                session.update(
                    status="complete",
                    proposal=None,
                    message="Лимит обращений исчерпан; требуется решение инженера.",
                )
            else:
                context = build_context(store, version, session, settings)
                selected = recommendation(context)
                selected = await run_in_threadpool(explain, context, selected, settings)
                session["steps"] += 1
                selected.update(id=f"proposal-{uuid4().hex}", run_id=run["id"])
                session.update(status="pending", proposal=selected, message=None)
        store.save_agent_session(version_id, session)
    except Exception:
        logger.exception("Ошибка обработки рекомендации для версии %s", version_id)
        session.update(
            status="error", message="Не удалось обработать рекомендацию. Повторите попытку."
        )
        store.save_agent_session(version_id, session)


@router.get("/versions/{version_id}/agent")
def agent_state(version_id: str, store: StoreDep) -> dict:
    _version(store, version_id)
    return _session(store, version_id)


@router.post("/versions/{version_id}/agent/start")
async def start_agent(version_id: str, store: StoreDep, request: Request) -> dict:
    _version(store, version_id)
    session = _session(store, version_id)
    if session["status"] in ("pending", "complete"):
        return session
    if session["steps"] >= MAX_STEPS:
        raise ServiceError(409, "agent_limit", "Лимит обращений агента исчерпан")
    _start_job(request.app, version_id, "recommend")
    session.update(status="processing", message="Подготовка рекомендации")
    store.save_agent_session(version_id, session)
    return session


@router.post("/versions/{version_id}/agent/decision")
async def decide(
    version_id: str, payload: DecisionInput, store: StoreDep, request: Request
) -> dict:
    _version(store, version_id)
    session = _session(store, version_id)
    proposal = session.get("proposal")
    if session["status"] != "pending" or not proposal or proposal["id"] != payload.proposal_id:
        raise ServiceError(409, "proposal_stale", "Предложение уже обработано или устарело")
    if (store.latest_run(version_id) or {}).get("id") != proposal["run_id"]:
        raise ServiceError(409, "proposal_stale", "Расчёт изменился; обновите рекомендацию")
    decision = {**proposal, "outcome": payload.outcome}
    session["decisions"].append(decision)
    session["proposal"] = None
    if payload.outcome == "rejected":
        next_action = "recommend"
    elif proposal["action"] == "tune_config":
        next_action = "calculate"
    else:
        next_action = None
        if proposal["action"] == "train_request":
            session["draft"] = {
                "mode": "finetune",
                "status": "draft",
                "version_id": version_id,
                "reason": proposal["params"].get("reason"),
                "based_on": proposal["based_on"],
            }
    if next_action:
        _start_job(request.app, version_id, next_action)
        session.update(
            status="processing",
            message="Выполняется расчёт"
            if next_action == "calculate"
            else "Подготовка рекомендации",
        )
    else:
        session.update(status="complete", message="Решение инженера сохранено")
    store.save_agent_session(version_id, session)
    return session


@router.websocket("/versions/{version_id}/agent/ws")
async def agent_ws(websocket: WebSocket, version_id: str) -> None:
    settings = get_settings()
    origin = websocket.headers.get("origin")
    if origin and origin not in settings.cors_origins:
        await websocket.close(code=1008)
        return
    store = websocket.app.state.store
    if store.get_version(version_id) is None:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    previous = None
    try:
        while True:
            state = _session(store, version_id)
            if state != previous:
                await websocket.send_json({"type": "agent.state", "state": state})
                previous = state
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=1)
                if message == "ping":
                    await websocket.send_json({"type": "pong"})
            except TimeoutError:
                pass
    except WebSocketDisconnect:
        return
