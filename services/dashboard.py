"""Live text-chat dashboard."""

from __future__ import annotations

import hashlib
import secrets
import time
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from config import DASHBOARD_PASSWORD, DASHBOARD_USER, LLM_UNHEALTHY_MS, SLOT_STUCK_SECONDS
from services import aws_observability as aws
from services import session_store

router = APIRouter()
_security = HTTPBasic(auto_error=False)
_DASHBOARD_COOKIE = "ivoxera_dashboard"


def _dashboard_cookie_value() -> str:
    material = f"{DASHBOARD_USER or 'admin'}:{DASHBOARD_PASSWORD}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _credentials_valid(
    request: Request,
    creds: Optional[HTTPBasicCredentials],
) -> bool:
    cookie = request.cookies.get(_DASHBOARD_COOKIE, "")
    expected_cookie = _dashboard_cookie_value()
    if cookie and secrets.compare_digest(cookie, expected_cookie):
        return True
    if creds is None:
        return False
    user_ok = secrets.compare_digest(creds.username, DASHBOARD_USER or "admin")
    pass_ok = secrets.compare_digest(creds.password, DASHBOARD_PASSWORD)
    return user_ok and pass_ok


def _auth(
    request: Request,
    creds: Optional[HTTPBasicCredentials] = Depends(_security),
) -> str:
    if not DASHBOARD_PASSWORD:
        raise HTTPException(status_code=404)
    if not _credentials_valid(request, creds):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="dashboard login required",
            headers={"WWW-Authenticate": 'Basic realm="iVoxera dashboard"'},
        )
    return creds.username if creds is not None else (DASHBOARD_USER or "admin")


def _summarise_active(session_id: str) -> dict | None:
    sess = session_store.get_session(session_id)
    if not sess:
        return None
    live = session_store.get_active_chats().get(session_id)
    agent = getattr(live, "agent", None)
    llm = getattr(agent, "llm", None)
    last_llm_ms = int(getattr(llm, "last_latency_ms", 0.0) or 0.0)

    slot_entered_at = sess.get("slot_entered_at")
    stuck_seconds = None
    if slot_entered_at is not None:
        stuck_seconds = max(0.0, time.monotonic() - slot_entered_at)

    unhealthy_reasons: list[str] = []
    if stuck_seconds is not None and stuck_seconds > SLOT_STUCK_SECONDS:
        unhealthy_reasons.append(f"slot stuck {int(stuck_seconds)}s")
    if last_llm_ms > LLM_UNHEALTHY_MS:
        unhealthy_reasons.append(f"LLM {last_llm_ms}ms")

    started = sess.get("start")
    elapsed_s = 0
    if started is not None:
        elapsed_s = int((datetime.now(tz=ZoneInfo("America/Los_Angeles")) - started).total_seconds())

    slots = sess.get("slots") or {}
    filled = len([v for v in slots.values() if v is not None])
    total = len(slots)
    current_slot = sess.get("current_slot")
    current_question = (sess.get("questions") or {}).get(current_slot)
    state = getattr(agent, "state", None)

    return {
        "session_id": session_id,
        "participant_name": sess.get("participant_name") or session_id,
        "language": sess.get("language"),
        "consent": (sess.get("pre_survey") or {}).get("consent"),
        "status": getattr(live, "status", "active"),
        "current_slot": current_slot,
        "current_question": current_question,
        "last_llm_ms": last_llm_ms,
        "health": "unhealthy" if unhealthy_reasons else "healthy",
        "unhealthy_reasons": unhealthy_reasons,
        "slot_stuck_seconds": int(stuck_seconds) if stuck_seconds is not None else None,
        "elapsed_s": elapsed_s,
        "started_at": started.isoformat() if started is not None else None,
        "progress": {"filled": filled, "total": total},
        "slots_filled": slots,
        "recent_turns": list(sess.get("history") or [])[-20:],
        "error": sess.get("error"),
        "done": bool(getattr(state, "is_done", False)) if state is not None else False,
    }


@router.get("/api/chats/{session_id}/transcript")
async def api_chat_transcript(session_id: str, _user: str = Depends(_auth)) -> JSONResponse:
    """Full persisted transcript (metadata, questions, results, history) for a
    completed session."""
    transcript = session_store.get_transcript(session_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail=f"no transcript for {session_id}")
    return JSONResponse(transcript)


@router.get("/api/chats")
async def api_chats(_user: str = Depends(_auth)) -> JSONResponse:
    active = []
    for session_id in list(session_store.get_active_chats().keys()):
        summary = _summarise_active(session_id)
        if summary is not None:
            active.append(summary)
    return JSONResponse({
        "worker_id": aws.worker_id(),
        "generated_at": int(time.time()),
        "active": active,
        "completed": session_store.get_completed_chats(),
        "thresholds": {
            "llm_unhealthy_ms": LLM_UNHEALTHY_MS,
            "slot_stuck_seconds": SLOT_STUCK_SECONDS,
        },
    })


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>iVoxera - live chats</title>
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  :root { --bg:#101216; --panel:#171a21; --line:#292f3a; --text:#e9ecf2; --muted:#8c96a8; --ok:#38c172; --warn:#f0a020; --err:#e5484d; --accent:#5d9cec; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif; background:var(--bg); color:var(--text); }
  header { display:flex; justify-content:space-between; align-items:center; padding:16px 22px; background:var(--panel); border-bottom:1px solid var(--line); }
  h1 { margin:0; font-size:18px; }
  main { display:grid; grid-template-columns: minmax(360px, 1fr) minmax(320px, 460px); height:calc(100vh - 57px); }
  section { padding:16px; overflow:auto; }
  h2 { margin:8px 0 12px; color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.08em; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:12px; }
  .card { border:1px solid var(--line); border-radius:8px; background:var(--panel); padding:14px; cursor:pointer; }
  .card.active { border-color:var(--accent); }
  .top { display:flex; justify-content:space-between; gap:12px; align-items:center; }
  .name { font-weight:650; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .pill { border-radius:999px; padding:3px 8px; font-size:11px; color:#08120c; background:var(--ok); }
  .pill.bad { background:var(--err); color:#fff; }
  .muted { color:var(--muted); font-size:12px; }
  .question { margin:10px 0; line-height:1.35; }
  button { border:1px solid var(--line); border-radius:6px; color:var(--text); background:#202633; padding:7px 10px; cursor:pointer; }
  button.danger { border-color:#87333a; background:#321b20; color:#ffb3b8; }
  #detail { border-left:1px solid var(--line); background:#12151b; }
  .turn { border-bottom:1px solid var(--line); padding:9px 0; }
  .speaker { color:var(--accent); font-size:12px; text-transform:uppercase; }
  .text { white-space:pre-wrap; line-height:1.4; }
  .empty { color:var(--muted); padding:20px; }
  @media (max-width: 850px) { main { grid-template-columns:1fr; height:auto; } #detail { border-left:0; border-top:1px solid var(--line); } }
</style>
</head>
<body>
<header>
  <h1>iVoxera Live Chats</h1>
  <div class="muted" id="meta">loading</div>
</header>
<main>
  <section>
    <h2>Active Conversations</h2>
    <div class="grid" id="active"></div>
    <h2>Completed</h2>
    <div class="grid" id="completed"></div>
  </section>
  <section id="detail"><div class="empty">Select a conversation.</div></section>
</main>
<script>
let selected = null;
let latest = {active: [], completed: []};
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = s => s ? `${Math.floor(s/60)}m ${s%60}s` : '0s';

function card(c, completed=false) {
  const id = c.session_id;
  const cls = selected === id ? 'card active' : 'card';
  const progress = c.progress ? `${c.progress.filled}/${c.progress.total}` : '';
  return `<div class="${cls}" onclick="select('${esc(id)}')">
    <div class="top"><div class="name">${esc(c.participant_name)}</div><span class="pill ${c.health === 'unhealthy' ? 'bad' : ''}">${esc(c.status || c.health || 'done')}</span></div>
    <div class="muted">${esc(c.language || 'auto')} · ${completed ? esc(c.duration_s || 0) + 's' : fmt(c.elapsed_s)} · ${esc(progress)}</div>
    <div class="question">${esc(c.current_question || c.current_slot || 'No active question')}</div>
    ${completed ? '' : `<button class="danger" onclick="endChat(event, '${esc(id)}')">End Session</button>`}
  </div>`;
}

function select(id) { selected = id; render(); }

async function endChat(ev, id) {
  ev.stopPropagation();
  await fetch(`/api/chat/sessions/${encodeURIComponent(id)}/end`, {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({status:'admin_stop'})
  });
  await load();
}

function render() {
  document.getElementById('active').innerHTML = latest.active.length ? latest.active.map(c => card(c)).join('') : '<div class="empty">No active chats.</div>';
  document.getElementById('completed').innerHTML = latest.completed.length ? latest.completed.map(c => card(c, true)).join('') : '<div class="empty">No completed chats yet.</div>';
  const chosen = latest.active.find(c => c.session_id === selected) || latest.completed.find(c => c.session_id === selected);
  if (!chosen) {
    document.getElementById('detail').innerHTML = '<div class="empty">Select a conversation.</div>';
    return;
  }
  const turns = (chosen.recent_turns || []).map(t => `<div class="turn"><div class="speaker">${esc(t.speaker)}</div><div class="text">${esc(t.text)}</div></div>`).join('');
  document.getElementById('detail').innerHTML = `<h2>Survey Status</h2>
    <div class="question">${esc(chosen.participant_name)}</div>
    <div class="muted">Session ${esc(chosen.session_id)} · language ${esc(chosen.language || 'auto')} · consent ${esc(chosen.consent || '-')} · LLM ${esc(chosen.last_llm_ms || 0)}ms</div>
    <h2>Current Question</h2><div class="question">${esc(chosen.current_question || chosen.current_slot || '-')}</div>
    <h2>Latest Messages</h2>${turns || '<div class="empty">No messages yet.</div>'}`;
}

async function load() {
  const res = await fetch('/api/chats', {cache:'no-store'});
  latest = await res.json();
  document.getElementById('meta').textContent = `worker ${latest.worker_id} · active ${latest.active.length} · ${new Date().toLocaleTimeString()}`;
  render();
}
setInterval(load, 2000);
load();
</script>
</body>
</html>"""


_DASHBOARD_LOGIN_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dashboard login</title>
<style>
  body { margin:0; min-height:100vh; display:grid; place-items:center; background:#101216; color:#e9ecf2; font-family:Segoe UI, sans-serif; }
  form { width:min(360px, calc(100vw - 32px)); padding:24px; border:1px solid #292f3a; border-radius:10px; background:#171a21; }
  h1 { margin:0 0 20px; font-size:20px; }
  label { display:block; margin:12px 0 6px; color:#b8c0cf; }
  input, button { width:100%; padding:11px; border-radius:6px; font:inherit; }
  input { border:1px solid #3a4250; background:#101216; color:#fff; }
  button { margin-top:18px; border:0; background:#5d9cec; color:#fff; cursor:pointer; font-weight:650; }
  #error { min-height:20px; margin-top:12px; color:#ff7478; }
</style>
</head>
<body>
<form id="login">
  <h1>Live survey dashboard</h1>
  <label for="username">Username</label>
  <input id="username" autocomplete="username" value="admin" required />
  <label for="password">Password</label>
  <input id="password" type="password" autocomplete="current-password" required />
  <button type="submit">Sign in</button>
  <div id="error" role="alert"></div>
</form>
<script>
document.getElementById('login').addEventListener('submit', async (event) => {
  event.preventDefault();
  const error = document.getElementById('error');
  error.textContent = '';
  const response = await fetch('/api/dashboard/login', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      username: document.getElementById('username').value,
      password: document.getElementById('password').value
    })
  });
  if (!response.ok) {
    error.textContent = 'Invalid username or password.';
    return;
  }
  window.location.replace('/dashboard');
});
</script>
</body>
</html>"""


@router.get("/dashboard/login", response_class=HTMLResponse)
async def dashboard_login() -> HTMLResponse:
    if not DASHBOARD_PASSWORD:
        raise HTTPException(status_code=404)
    return HTMLResponse(_DASHBOARD_LOGIN_HTML)


@router.post("/api/dashboard/login")
async def dashboard_login_submit(request: Request) -> JSONResponse:
    if not DASHBOARD_PASSWORD:
        raise HTTPException(status_code=404)
    try:
        payload = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="invalid login request") from exc
    username = str(payload.get("username") or "")
    password = str(payload.get("password") or "")
    user_ok = secrets.compare_digest(username, DASHBOARD_USER or "admin")
    pass_ok = secrets.compare_digest(password, DASHBOARD_PASSWORD)
    if not (user_ok and pass_ok):
        raise HTTPException(status_code=401, detail="invalid credentials")
    response = JSONResponse({"ok": True})
    response.set_cookie(
        _DASHBOARD_COOKIE,
        _dashboard_cookie_value(),
        httponly=True,
        samesite="strict",
        max_age=8 * 60 * 60,
        path="/",
    )
    return response


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    creds: Optional[HTTPBasicCredentials] = Depends(_security),
):
    if not DASHBOARD_PASSWORD:
        raise HTTPException(status_code=404)
    if not _credentials_valid(request, creds):
        return RedirectResponse("/dashboard/login", status_code=303)
    return HTMLResponse(_DASHBOARD_HTML)
