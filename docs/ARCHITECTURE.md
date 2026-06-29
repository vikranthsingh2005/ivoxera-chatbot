# Architecture

The application is a FastAPI text-chat survey service. It exposes health, chat session, chat message, session snapshot, session end, and dashboard endpoints.

Runtime flow:

1. Client creates a chat session through `/api/chat/sessions`.
2. `ChatSessionManager` creates a `SurveyAgent` and stores session state in `session_store`.
3. Participant messages are posted to `/api/chat/sessions/{session_id}/messages`.
4. `SurveyAgent` builds a session snapshot, asks the local vLLM endpoint for one structured `fill_slot` decision, validates the decision, applies state changes, and returns chat text.
5. Completed transcripts and diagnostic logs are optionally uploaded through the AWS observability hooks.

Core modules:

- `app.py`: FastAPI routes, lifespan setup, health response, dashboard router.
- `services/chat_pipeline.py`: session creation, message routing, duplicate message handling, response payloads.
- `services/survey_agent.py`: survey state machine, prompt construction, LLM decision handling, validation guards.
- `services/local_llm.py`: OpenAI-compatible client for local vLLM.
- `services/session_store.py`: in-memory session rows, transcripts, summaries, observability uploads.
- `services/dashboard.py`: protected live chat dashboard.