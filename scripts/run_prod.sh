#!/usr/bin/env bash
# Production supervisor for the survey app.
#
# Keeps the FastAPI app (and optionally a cloudflared tunnel) running,
# restarting either process with backoff if it crashes. Completed-session
# transcripts survive restarts via the SQLite store (data/sessions.db).
#
# Usage:
#   ./scripts/run_prod.sh            # app only
#   TUNNEL=1 ./scripts/run_prod.sh   # app + cloudflared quick tunnel
#
# Environment:
#   APP_PORT (default 5019), APP_HOST (default 127.0.0.1)
#   PYTHON   (default .venv-wsl/bin/python)

set -u
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-.venv-wsl/bin/python}"
APP_PORT="${APP_PORT:-5019}"
TUNNEL="${TUNNEL:-0}"
APP_LOG="/tmp/app_serve.log"
TUNNEL_LOG="/tmp/cf_tunnel.log"

app_pid=""
tunnel_pid=""

cleanup() {
  [ -n "$app_pid" ] && kill "$app_pid" 2>/dev/null
  [ -n "$tunnel_pid" ] && kill "$tunnel_pid" 2>/dev/null
  exit 0
}
trap cleanup INT TERM

start_app() {
  echo "[supervisor] starting app on port ${APP_PORT}"
  "$PYTHON" app.py >>"$APP_LOG" 2>&1 &
  app_pid=$!
}

start_tunnel() {
  echo "[supervisor] starting cloudflared tunnel"
  cloudflared tunnel --config /dev/null --url "http://localhost:${APP_PORT}" >>"$TUNNEL_LOG" 2>&1 &
  tunnel_pid=$!
  sleep 8
  grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$TUNNEL_LOG" | tail -1 || true
}

start_app
[ "$TUNNEL" = "1" ] && start_tunnel

backoff=2
while true; do
  sleep 5
  if ! kill -0 "$app_pid" 2>/dev/null; then
    echo "[supervisor] app died, restarting in ${backoff}s"
    sleep "$backoff"
    backoff=$((backoff < 60 ? backoff * 2 : 60))
    start_app
  else
    backoff=2
  fi
  if [ "$TUNNEL" = "1" ] && ! kill -0 "$tunnel_pid" 2>/dev/null; then
    echo "[supervisor] tunnel died, restarting"
    start_tunnel
  fi
done
