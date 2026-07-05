"""FastAPI server for the iVoxera bilingual text-chat survey."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from services import aws_observability as aws
from services import model_manager, session_store
from services.chat_pipeline import ChatSessionManager
from services.dashboard import router as dashboard_router
from services.local_llm import shutdown_shared_client
from services.survey_config_loader import load_survey_config

APP_LOG_FILE = os.environ.get("APP_LOG_FILE", os.path.abspath("./logs/app.log"))
os.makedirs(os.path.dirname(APP_LOG_FILE), exist_ok=True)

_NOISY_ACCESS_PATTERN = re.compile(r'"(GET|POST|HEAD) (/health|/\.env)')


class _HealthAccessFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            return not _NOISY_ACCESS_PATTERN.search(record.getMessage())
        except Exception:
            return True


def _configure_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S"))
    root.addHandler(console)

    file_handler = RotatingFileHandler(APP_LOG_FILE, maxBytes=20 * 1024 * 1024, backupCount=3)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s :: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(file_handler)
    logging.getLogger("uvicorn.access").addFilter(_HealthAccessFilter())


_configure_logging()
logger = logging.getLogger("survey.app")

app = FastAPI(title="iVoxera Text Survey")
chat_manager = ChatSessionManager()
app.include_router(dashboard_router)

_CONFIG_CACHE: Optional[dict[str, Any]] = None


def load_config() -> dict[str, Any]:
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE
    return load_survey_config()


async def startup_event() -> None:
    global _CONFIG_CACHE
    _CONFIG_CACHE = load_survey_config()
    persona = (_CONFIG_CACHE.get("persona") or {}).get("name", "Sam")
    logger.info(
        "[startup] survey_config loaded (persona=%s, slots=%s)",
        persona,
        len(_CONFIG_CACHE.get("survey_slots", [])),
    )
    await model_manager.initialize()
    logger.info("[aws] %s", f"worker_id={aws.worker_id()} - S3/CloudWatch active" if aws.is_enabled() else "disabled")
    logger.info("startup complete - ready for text chat sessions")


async def shutdown_event() -> None:
    active = session_store.get_active_chats()
    if active:
        logger.warning("[shutdown] ending %s active chat session(s)", len(active))
        for session_id in list(active.keys()):
            try:
                await chat_manager.end_session(session_id, status="shutdown")
            except Exception as exc:
                logger.warning("[shutdown] failed to end session %s: %s", session_id, exc)
        try:
            await asyncio.sleep(1)
        except Exception:
            pass

    try:
        await shutdown_shared_client()
    except Exception as exc:
        logger.warning("[shutdown] local LLM client shutdown raised: %s", exc)
    try:
        model_manager.shutdown_vllm()
    except Exception as exc:
        logger.warning("[shutdown] vLLM shutdown raised: %s", exc)
    logger.info("[shutdown] bye")


@asynccontextmanager
async def _lifespan(_: FastAPI):
    await startup_event()
    try:
        yield
    finally:
        await shutdown_event()


app.router.lifespan_context = _lifespan


class CreateSessionRequest(BaseModel):
    participant_name: str | None = Field(default=None, max_length=120)
    language: str | None = Field(default="auto", pattern="^(auto|en|es)$")


class ChatMessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    language: str | None = Field(default="auto", pattern="^(auto|en|es)$")
    message_id: str | None = Field(default=None, max_length=120)


class EndSessionRequest(BaseModel):
    status: str | None = Field(default="ended_by_user", max_length=80)


@app.post("/api/chat/sessions")
async def create_chat_session(payload: CreateSessionRequest | None = None) -> JSONResponse:
    payload = payload or CreateSessionRequest()
    result = await chat_manager.create_session(
        participant_name=payload.participant_name,
        language=payload.language or "auto",
        config=load_config(),
    )
    return JSONResponse(result)


@app.post("/api/chat/sessions/{session_id}/messages")
async def send_chat_message(session_id: str, payload: ChatMessageRequest) -> JSONResponse:
    try:
        result = await chat_manager.send_message(
            session_id,
            payload.message,
            language=payload.language or "auto",
            message_id=payload.message_id,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found") from None
    return JSONResponse(result)


@app.get("/api/chat/sessions/{session_id}")
async def get_chat_session(session_id: str) -> JSONResponse:
    try:
        return JSONResponse(chat_manager.get_session(session_id))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found") from None


@app.post("/api/chat/sessions/{session_id}/end")
async def end_chat_session(session_id: str, payload: EndSessionRequest | None = None) -> JSONResponse:
    payload = payload or EndSessionRequest()
    try:
        return JSONResponse(await chat_manager.end_session(session_id, status=payload.status or "ended_by_user"))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found") from None


@app.post("/api/chat/sessions/{session_id}/tick")
async def tick_chat_session(session_id: str) -> JSONResponse:
    """Silence watchdog. The UI polls this while waiting on the participant so
    the assistant can nudge them (and eventually pause) after a stretch of no
    reply. Returns an empty message until the idle threshold is crossed."""
    try:
        return JSONResponse(await chat_manager.tick(session_id))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found") from None


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "worker_id": aws.worker_id(),
        "active_chats": len(session_store.get_active_chats()),
    })


_CHAT_UI_PATH = os.path.join(os.path.dirname(__file__), "static", "chat.html")


@app.get("/chat")
async def chat_ui() -> FileResponse:
    """Simple browser chat UI for local survey testing."""
    return FileResponse(_CHAT_UI_PATH, media_type="text/html")


if __name__ == "__main__":
    # Keep the direct `python app.py` command aligned with the local chat URL
    # and Tailscale Funnel setup used by this project. Environment variables
    # still allow deployment-specific overrides.
    uvicorn.run(
        app,
        host=os.getenv("APP_HOST", "127.0.0.1"),
        port=int(os.getenv("APP_PORT", "5019")),
    )
