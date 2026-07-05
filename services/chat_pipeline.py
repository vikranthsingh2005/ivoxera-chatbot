"""Text chat orchestration around the reusable SurveyAgent state machine."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from services import session_store
from services.survey_agent import SurveyAgent, sanitize_participant_text


@dataclass
class ChatSession:
    session_id: str
    agent: SurveyAgent
    participant_name: str
    language: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed: bool = False
    status: str = "active"
    message_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ChatSessionManager:
    def __init__(self, agent_factory: Callable[..., SurveyAgent] = SurveyAgent):
        self._agent_factory = agent_factory
        self._sessions: dict[str, ChatSession] = {}

    async def create_session(
        self,
        *,
        participant_name: str | None = None,
        language: str = "auto",
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session_id = f"chat_{uuid.uuid4().hex}"
        name = (participant_name or "").strip() or session_id
        agent = self._agent_factory(session_id, name, None)
        if config is not None:
            agent.state.config = config
        if language in {"en", "es"}:
            agent.state.language = language
            session_store.set_language(session_id, language)

        session = ChatSession(
            session_id=session_id,
            agent=agent,
            participant_name=name,
            language=agent.state.language,
        )
        self._sessions[session_id] = session
        session_store.register_active(session_id, session)
        opener = await self._collect(agent.opener())
        session.updated_at = time.time()
        return self._response(session, opener)

    async def send_message(
        self,
        session_id: str,
        message: str,
        *,
        language: str = "auto",
        message_id: str | None = None,
    ) -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        if session.completed:
            return self._response(session, "", status=session.status)
        if message_id and message_id in session.message_cache:
            cached = dict(session.message_cache[message_id])
            cached["duplicate"] = True
            return cached

        async with session.lock:
            # Do not infer language or intent in the API layer. The LLM sees the
            # raw text and decides whether to switch language, answer, clarify,
            # or keep the survey moving.
            if language in {"en", "es"}:
                session.agent.state.language = language
                session_store.set_language(session_id, language)

            reply = await self._collect(session.agent.handle_user(message))
            if session.agent.is_done:
                session.completed = True
                session.status = session.agent.state.final_status or "completed"
                session_store.unregister_active(session_id)
            session.language = session.agent.state.language
            session.updated_at = time.time()
            result = self._response(session, reply, status=session.status)
            if message_id:
                session.message_cache[message_id] = dict(result)
            return result

    async def tick(self, session_id: str) -> dict[str, Any]:
        """Drive the agent's silence watchdog. The UI calls this on an
        inactivity timer while it waits for the participant. Returns the normal
        response payload; ``message`` is empty when nothing has fired yet (the
        participant simply hasn't been idle long enough)."""
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        if session.completed:
            return self._response(session, "", status=session.status)

        async with session.lock:
            status = session.agent.runtime_status()
            if not status:
                session.updated_at = time.time()
                return self._response(session, "", status=session.status)

            say = sanitize_participant_text(str(status.get("say") or ""))
            if say:
                session.agent.state.append_assistant(say)
                session_store.log_turn(session_id, "assistant", say, intent="dead_air")
            if status.get("terminate") and not session.completed:
                new_status = status.get("status") or "dead_air_ended"
                await session.agent.force_end(new_status)
                session.completed = True
                session.status = new_status
                session_store.unregister_active(session_id)
            session.updated_at = time.time()
            return self._response(session, say, status=session.status)

    def get_session(self, session_id: str) -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return self._snapshot(session)

    async def end_session(self, session_id: str, *, status: str = "ended_by_user") -> dict[str, Any]:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        async with session.lock:
            if not session.completed:
                await session.agent.force_end(status)
                session.completed = True
                session.status = status
            session.updated_at = time.time()
            return self._snapshot(session)

    async def _collect(self, agen) -> str:
        clauses: list[str] = []
        async for clause in agen:
            if isinstance(clause, tuple):
                text = str(clause[0] or "").strip()
            else:
                text = str(clause or "").strip()
            text = sanitize_participant_text(text)
            if text:
                clauses.append(text)
        return "\n\n".join(clauses).strip()

    def _current_question(self, session: ChatSession) -> str | None:
        state = session.agent.state
        slot_id = state.current_slot
        if not slot_id:
            return None
        row = session_store.get_session(session.session_id) or {}
        return (row.get("questions") or {}).get(slot_id)

    def _snapshot(self, session: ChatSession) -> dict[str, Any]:
        state = session.agent.state
        row = session_store.get_session(session.session_id) or {}
        history = list(row.get("history") or [])
        llm = getattr(session.agent, "llm", None)
        return {
            "session_id": session.session_id,
            "participant_name": session.participant_name,
            "language": state.language or session.language,
            "status": session.status,
            "completed": session.completed,
            "current_slot": state.current_slot,
            "current_question": self._current_question(session),
            "consent": state.consent,
            "slots": dict(state.slots),
            "branch_facts": dict(state.branch_facts),
            "history": history,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "last_llm_ms": int(getattr(llm, "last_latency_ms", 0.0) or 0.0),
        }

    def _response(self, session: ChatSession, message: str, *, status: str | None = None) -> dict[str, Any]:
        payload = self._snapshot(session)
        payload.update({
            "message": message,
            "status": status or payload["status"],
            "completed": session.completed,
        })
        return payload


chat_manager = ChatSessionManager()
