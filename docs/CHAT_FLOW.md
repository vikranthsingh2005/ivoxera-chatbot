# Chat Flow

## Session Start

1. `POST /api/chat/sessions` creates a session id.
2. `ChatSessionManager` starts a `SurveyAgent` and registers it as active.
3. The opener is returned as the first chat message.

## Participant Message

1. `POST /api/chat/sessions/{session_id}/messages` receives message text.
2. Optional language auto-detection updates the active language.
3. The agent builds a read-only session snapshot for the LLM.
4. The LLM returns guided JSON for the `fill_slot` tool.
5. The agent validates slot/action/value consistency and applies state changes.
6. The response payload includes `message`, `current_slot`, `current_question`, filled slots, and completion status.

## Session End

A session ends when the survey completes, the participant declines or opts out, an admin/user ends it through the API, or shutdown finalizes active sessions.