"""Chat session store: live sessions in memory, completed sessions persisted
to SQLite (summary + full transcript) so they survive restarts."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo

from config import DASHBOARD_SESSION_LIMIT, SESSION_DB_FILE
from services import aws_observability as aws

logger = logging.getLogger("survey.session")

PACIFIC = ZoneInfo("America/Los_Angeles")

sessions: dict[str, dict] = {}
active_chats: dict[str, object] = {}
completed_chats: deque[dict] = deque(maxlen=max(1, DASHBOARD_SESSION_LIMIT))

# ---------------------------------------------------------------------------
# SQLite persistence for completed sessions. Writes happen once per session
# end, so a short-lived synchronous connection per operation is fine.
# ---------------------------------------------------------------------------
_DB_LOCK = threading.Lock()


def _db_connect() -> sqlite3.Connection | None:
    if not SESSION_DB_FILE:
        return None
    os.makedirs(os.path.dirname(SESSION_DB_FILE), exist_ok=True)
    conn = sqlite3.connect(SESSION_DB_FILE, timeout=5.0)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS completed_sessions (
            session_id TEXT PRIMARY KEY,
            participant_name TEXT,
            status TEXT,
            ended_at TEXT,
            duration_s INTEGER,
            language TEXT,
            summary_json TEXT NOT NULL,
            transcript_json TEXT NOT NULL,
            logs_txt TEXT
        )"""
    )
    return conn


def _db_save_completed(summary: dict, transcript: dict, logs_txt: str) -> None:
    try:
        with _DB_LOCK:
            conn = _db_connect()
            if conn is None:
                return
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO completed_sessions "
                    "(session_id, participant_name, status, ended_at, duration_s, "
                    " language, summary_json, transcript_json, logs_txt) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        summary.get("session_id"),
                        summary.get("participant_name"),
                        summary.get("status"),
                        summary.get("ended_at"),
                        int(summary.get("duration_s") or 0),
                        summary.get("language"),
                        json.dumps(summary, ensure_ascii=False, default=str),
                        json.dumps(transcript, ensure_ascii=False, default=str),
                        logs_txt,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
    except Exception as exc:  # noqa: BLE001 - persistence must never break a chat
        logger.warning("[session] failed to persist completed session: %s", exc)


def _db_load_recent(limit: int) -> list[dict]:
    try:
        with _DB_LOCK:
            conn = _db_connect()
            if conn is None:
                return []
            try:
                rows = conn.execute(
                    "SELECT summary_json FROM completed_sessions "
                    "ORDER BY ended_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            finally:
                conn.close()
        return [json.loads(row[0]) for row in rows]
    except Exception as exc:  # noqa: BLE001
        logger.warning("[session] failed to load persisted sessions: %s", exc)
        return []


def get_transcript(session_id: str) -> dict | None:
    """Full persisted transcript for a completed session, or None."""
    try:
        with _DB_LOCK:
            conn = _db_connect()
            if conn is None:
                return None
            try:
                row = conn.execute(
                    "SELECT transcript_json FROM completed_sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            finally:
                conn.close()
        return json.loads(row[0]) if row else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("[session] failed to read transcript %s: %s", session_id, exc)
        return None


def _restore_completed_from_db() -> None:
    for summary in reversed(_db_load_recent(max(1, DASHBOARD_SESSION_LIMIT))):
        completed_chats.appendleft(summary)
    if completed_chats:
        logger.info(
            "[session] restored %s completed session(s) from %s",
            len(completed_chats),
            SESSION_DB_FILE,
        )


_restore_completed_from_db()

_FINALIZED_RETENTION = 5000
_finalized_session_ids: deque[str] = deque()
_finalized_session_id_set: set[str] = set()


def _now_pt() -> datetime:
    return datetime.now(tz=PACIFIC)


def _fire(coro) -> None:
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        return
    if loop.is_running():
        loop.create_task(coro)


def _mark_finalized(session_id: str) -> bool:
    if session_id in _finalized_session_id_set:
        return False
    _finalized_session_id_set.add(session_id)
    _finalized_session_ids.append(session_id)
    if len(_finalized_session_ids) > _FINALIZED_RETENTION:
        old = _finalized_session_ids.popleft()
        _finalized_session_id_set.discard(old)
    return True


def register_active(session_id: str, session_obj: object) -> None:
    active_chats[session_id] = session_obj


def unregister_active(session_id: str) -> None:
    active_chats.pop(session_id, None)


def get_active_chats() -> dict[str, object]:
    return dict(active_chats)


def get_completed_chats() -> list[dict]:
    return list(completed_chats)


def start_session(
    session_id: str,
    config: dict | None = None,
    participant_name: str | None = None,
) -> dict:
    """Create a chat session row."""
    sid = session_id
    cfg = config or {}
    name = participant_name or sid
    sessions[sid] = {
        "session_id": sid,
        "participant_name": name,
        "config": cfg,
        "language": None,
        "pre_survey": {"consent": None, "language_choice": None},
        "slots": {slot["id"]: None for slot in cfg.get("survey_slots", [])},
        "questions": {},
        "notes": [],
        "history": [],
        "events": [],
        "start": _now_pt(),
        "error": None,
        "current_slot": None,
        "slot_entered_at": None,
    }
    aws.record_event("ChatStarted")
    return sessions[sid]


def get_session(session_id: str) -> dict | None:
    return sessions.get(session_id)


def is_finalized_session(session_id: str) -> bool:
    return session_id in _finalized_session_id_set


def set_language(session_id: str, lang: str) -> None:
    sess = sessions.get(session_id)
    if not sess:
        return
    sess["language"] = lang
    sess.setdefault("pre_survey", {})["language_choice"] = lang


def set_consent(session_id: str, consent: str) -> None:
    sess = sessions.get(session_id)
    if not sess:
        return
    sess.setdefault("pre_survey", {})["consent"] = consent


def update_field(session_id: str, slot_id: str, value: str) -> None:
    sess = sessions.get(session_id)
    if sess and slot_id in sess.get("slots", {}):
        sess["slots"][slot_id] = value


def record_question(session_id: str, slot_id: str, question_text: str) -> None:
    if not slot_id:
        return
    sess = sessions.get(session_id)
    if not sess:
        return
    sess.setdefault("questions", {})[slot_id] = question_text
    if sess.get("current_slot") != slot_id:
        sess["current_slot"] = slot_id
        sess["slot_entered_at"] = time.monotonic()


def add_note(session_id: str, note: str) -> None:
    sess = sessions.get(session_id)
    if not sess:
        return
    sess.setdefault("notes", []).append({"time_pt": _now_pt().isoformat(), "note": note})


def log_turn(session_id: str, speaker: str, text: str, intent: str | None = None) -> None:
    sess = sessions.get(session_id)
    if not sess:
        return
    sess.setdefault("history", []).append({
        "time_pt": _now_pt().isoformat(),
        "speaker": speaker,
        "text": text,
        "intent": intent,
    })


def log_error(session_id: str, error: str) -> None:
    sess = sessions.get(session_id)
    if sess:
        sess["error"] = error


def log_event(session_id: str, event_type: str, **fields) -> None:
    sess = sessions.get(session_id)
    if not sess:
        return
    evt = {"time_pt": _now_pt().isoformat(), "type": event_type}
    evt.update(fields)
    sess.setdefault("events", []).append(evt)


_STATUS_NOTES = {
    "completed": "Survey finished normally.",
    "declined": "Participant declined to participate.",
    "declined_mid_survey": "Participant declined to continue mid-survey.",
    "opt_out": "Participant requested not to be contacted.",
    "followup_requested": "Participant requested a later follow-up.",
    "screened_out": "Participant did not meet screening criteria.",
    "screened_out_age": "Screened out: respondent is under 18.",
    "screened_out_zip": "Screened out: residence ZIP code is outside the service area.",
    "screened_out_boundary": "Screened out: residence is outside the district boundary.",
    "off_topic_ended": "Session ended due to repeated off-topic responses.",
    "unclassifiable_ended": "Session ended due to repeated unclassifiable responses.",
    "abusive": "Session ended due to abusive or hostile behavior.",
    "user_goodbye": "Participant said goodbye before completion.",
    "ended_by_user": "Session ended by participant or API request.",
    "admin_stop": "Operator ended the session from the dashboard.",
    "shutdown": "Worker shutting down.",
    "error": "Session ended due to an error.",
}


def _build_transcript(session_id: str, sess: dict, status: str, end_time: datetime, error_msg: str | None) -> dict:
    notes = [f"Status: {status}", _STATUS_NOTES.get(status, f"Session ended with status: {status}")]
    for note in sess.get("notes", []) or []:
        notes.append(f"Note: {note.get('note', '')}")
    if error_msg:
        notes.append(f"Error: {error_msg}")

    return {
        "metadata": {
            "session_id": session_id,
            "participant_name": sess.get("participant_name"),
            "language": sess.get("language"),
            "pre_survey": sess.get("pre_survey", {}),
            "session_start_pt": sess["start"].isoformat(),
            "session_end_pt": end_time.isoformat(),
            "status": status,
        },
        "questions": sess.get("questions", {}),
        "results": sess.get("slots", {}),
        "note": " | ".join(notes),
        "history": sess.get("history", []),
    }


def _build_logs_txt(session_id: str, sess: dict, status: str, error_msg: str | None) -> str:
    lines = [
        f"=== iVoxera chat diagnostic trace - {sess.get('participant_name') or session_id} ===",
        f"session_id    : {session_id}",
        f"started       : {sess['start'].isoformat()}",
        f"language      : {sess.get('language') or '-'}",
        f"consent       : {(sess.get('pre_survey') or {}).get('consent') or '-'}",
        f"final status  : {status}",
    ]
    if error_msg:
        lines.append(f"error         : {error_msg}")

    events = sess.get("events") or []
    llm_durs = [float(e.get("duration_ms", 0.0) or 0.0) for e in events if e.get("type") == "llm"]

    def _stats(vals: list[float]) -> str:
        if not vals:
            return "n=0"
        return f"n={len(vals)} avg={sum(vals)/len(vals):.0f}ms max={max(vals):.0f}ms min={min(vals):.0f}ms"

    lines.extend(["", "--- latency summary ---", f"LLM          : {_stats(llm_durs)}", ""])
    lines.append("--- events ---")
    for evt in events:
        lines.append(json.dumps(evt, ensure_ascii=False, default=str))

    notes = sess.get("notes") or []
    if notes:
        lines.extend(["", "--- notes ---"])
        for note in notes:
            lines.append(f"{note.get('time_pt','')} {note.get('note','')}")

    lines.extend(["", "--- final slot values ---"])
    for slot_id, value in (sess.get("slots") or {}).items():
        lines.append(f"{slot_id:<30} = {value!r}")
    return "\n".join(lines) + "\n"


def _summarise(session_id: str, sess: dict, end_time: datetime, status: str, error_msg: str | None) -> dict:
    start = sess.get("start")
    duration_s = int((end_time - start).total_seconds()) if start else 0
    return {
        "session_id": session_id,
        "participant_name": sess.get("participant_name") or session_id,
        "language": sess.get("language"),
        "status": status,
        "error": error_msg,
        "ended_at": end_time.isoformat(),
        "duration_s": duration_s,
        "slots_filled": sess.get("slots", {}),
        # Full turn history so the dashboard can show the transcript for
        # completed chats (the detail pane reads recent_turns).
        "recent_turns": list(sess.get("history") or []),
    }


def finish_session(session_id: str, status: str = "completed", error: str | None = None) -> None:
    sess = sessions.get(session_id)
    if not sess:
        return
    if not _mark_finalized(session_id):
        return

    end_time = _now_pt()
    error_msg = error or sess.get("error")
    summary = _summarise(session_id, sess, end_time, status, error_msg)
    completed_chats.appendleft(summary)

    transcript = _build_transcript(session_id, sess, status, end_time, error_msg)
    logs_txt = _build_logs_txt(session_id, sess, status, error_msg)
    participant_name = sess.get("participant_name") or session_id

    _db_save_completed(summary, transcript, logs_txt)

    aws.record_event(f"ChatEnded_{status}")
    duration = summary.get("duration_s") or 0
    _fire(aws.put_metric("ChatDuration", float(duration), "Seconds"))
    _fire(aws.upload_transcript(participant_name, session_id, transcript))
    _fire(aws.upload_logs(participant_name, session_id, logs_txt))

    unregister_active(session_id)
    sessions.pop(session_id, None)
    logger.info("[session] finalized %s status=%s duration=%ss", session_id, status, duration)

