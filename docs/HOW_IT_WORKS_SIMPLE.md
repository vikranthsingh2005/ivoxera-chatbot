# How It Works

1. A client creates a text-chat survey session.
2. The app sends the configured opener and language choice.
3. Each participant message is passed to `SurveyAgent`.
4. The local LLM returns one structured `fill_slot` decision with `reply_text`.
5. Runtime validation applies answers, advances slots, handles opt-out/follow-up/end actions, and returns the next chat reply.
6. The session can be fetched, ended, summarized, and optionally uploaded through AWS hooks.