# System Prompt Reference

The runtime prompt is assembled in `services/survey_agent.py::_build_system_prompt`.

It is intentionally config-driven and includes:

- persona and organization identity from `survey_config.json`,
- dynamic slot list and allowed values,
- ZIP/branch guidance from config,
- strict survey-scope constraints,
- strict tool-invocation contract (`fill_slot` exactly once per turn),
- turn-aware guidance from compact text-chat state fields:
  - `latest_participant_message`
  - `current_slot`
  - `current_question`
  - `pending_unclear_continue_confirmation`
  - `pending_satisfaction_confirmation`
  - `unclear_input`

The prompt requires live interviewer behavior:

- natural conversational responses,
- no out-of-scope drift,
- no invented facts,
- no JSON reply to participant,
- fallback to clarification instead of guessing slot values.

The exact runtime text should be read directly from source for the deployed commit:

- `services/survey_agent.py`
