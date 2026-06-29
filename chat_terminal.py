#!/usr/bin/env python3
"""Interactive terminal client for the text-chat survey API.

Usage (app must be running on port 5000):
    python chat_terminal.py
    python chat_terminal.py --base-url http://localhost:5000 --name "Alex"
"""

from __future__ import annotations

import argparse
import sys
import uuid

import httpx

from services.survey_config_loader import load_survey_config

DEFAULT_BASE = "http://localhost:5000"


def _assistant_name() -> str:
    return (load_survey_config().get("persona") or {}).get("name") or "Assistant"


def _post(client: httpx.Client, path: str, body: dict | None = None) -> dict:
    resp = client.post(path, json=body or {})
    if resp.status_code >= 400:
        print(f"\n[error] HTTP {resp.status_code}: {resp.text[:500]}", file=sys.stderr)
        sys.exit(1)
    return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the survey assistant in the terminal")
    parser.add_argument("--base-url", default=DEFAULT_BASE, help="Survey app URL")
    parser.add_argument("--name", default="", help="Participant name (optional)")
    parser.add_argument("--language", choices=("auto", "en", "es"), default="auto")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    with httpx.Client(base_url=base, timeout=120.0) as client:
        try:
            health = client.get("/health").json()
        except httpx.ConnectError:
            print(
                f"Cannot reach {base} — start the server first:\n"
                "  cd C:\\AI-Survey-text-chat\n"
                "  python app.py",
                file=sys.stderr,
            )
            sys.exit(1)

        print(f"Connected (worker={health.get('worker_id', '?')}). Type /quit to exit.\n")

        label = _assistant_name()
        created = _post(
            client,
            "/api/chat/sessions",
            {"participant_name": args.name or None, "language": args.language},
        )
        session_id = created["session_id"]
        print(f"{label}: {created.get('message', '')}\n")

        turn = 0
        while True:
            try:
                user = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user:
                continue
            if user.lower() in {"/quit", "/exit", "/q"}:
                break

            turn += 1
            reply = _post(
                client,
                f"/api/chat/sessions/{session_id}/messages",
                {"message": user, "message_id": f"t{turn}-{uuid.uuid4().hex[:8]}"},
            )
            print(f"\n{label}: {reply.get('message', '')}")
            slot = reply.get("current_slot")
            if slot:
                print(f"       [slot: {slot}]")
            if reply.get("completed"):
                print("\n[survey ended]")
                break
            print()

        _post(client, f"/api/chat/sessions/{session_id}/end", {"status": "ended_by_user"})
        print("Session ended. Bye.")


if __name__ == "__main__":
    main()
