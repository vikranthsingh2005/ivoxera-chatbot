"""SurveyAgent - the LLM-driven brain of one text survey session.

Owns the per-session ``SurveyState``, builds the system prompt from
``survey_config.json``, exposes a single ``fill_slot`` tool to the LLM,
and applies runtime invariants the LLM is *not* allowed to decide on
its own (abuse strike cap, off-topic strike cap, hold timeout, dead-air
watchdog, language-switch lock, person-switch lock, long-speech cap).

Public surface used by ``services.chat_pipeline``:

    agent = SurveyAgent(session_id, participant_name, None)
    await agent.opener()             -> first assistant message
    await agent.handle_user(text)    -> async generator of text clauses
    agent.is_done                    -> bool

The LLM generates all participant-facing chat text. Runtime validation applies
answers and advances slots; config supplies slot definitions and consent wording
the model may be instructed to use verbatim.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Callable, Optional

from config import TURN_LLM_BUDGET_SECONDS
from services import session_store
from services.local_llm import LocalLLM
from services.turn_manager import candidate_is_supported_by_user_text
from services.survey_config_loader import load_survey_config

logger = logging.getLogger("survey")

_MAX_HISTORY_TURNS_FOR_LLM = 80
_MAX_TURN_CHARS_FOR_LLM = 900
_UNCLEAR_INPUT_SENTINEL = "__UNCLEAR_INPUT__"

# Interrogative cues used when the recognizer DROPS the '?' on a final (the input layer
# frequently does: partial "what is this district ?" -> final "what is this
# district"). English wh-words are rarely non-questions. For Spanish we use
# ONLY the ACCENTED interrogative forms - the unaccented qué/cómo/cuándo/dónde
# are extremely common non-question words, so including them would over-fire.
# Punctuation ('?'/'¿') remains the primary signal; this is just a fallback.
_QUESTION_CUE_RE = re.compile(
    r"\b(what|what'?s|why|how|who|whom|whose|where|when|which)\b"
    r"|(\u00bfqu\u00e9|\bqu\u00e9\b|por\s+qu\u00e9|c\u00f3mo|cu\u00e1ndo|"
    r"d\u00f3nde|qui\u00e9n|cu\u00e1l|cu\u00e1nto)",
    re.IGNORECASE | re.UNICODE,
)

# High-precision yes/no question lead-ins, for when the input layer drops the trailing
# '?' on a final or the LLM paraphrases its re-ask without one (e.g. "could
# you tell me your ZIP code", "are you eighteen or older", "would you say
# positive or negative"). Requiring an auxiliary IMMEDIATELY followed by a
# pronoun (or a polite-request verb) keeps this from firing on ordinary
# statements like "I can help with that", so we never mistake a non-question
# for a question and leave the participant without a prompt.
_QUESTION_LEADIN_RE = re.compile(
    r"\b(can|could|would|will|do|does|did|are|is|was|were|have|has|may|should)\s+"
    r"(you|y['’]?all|we|i|it|they|he|she)\b"
    r"|\b(tell me|let me know|go ahead and)\b"
    r"|\b(podr[íi]a|puede|puedes|me\s+puede|d[íi]game|cu[ée]nteme|"
    r"quiere|prefiere|ser[íi]a)\b",
    re.IGNORECASE | re.UNICODE,
)

_SLOT_REASK_ACTIONS = {
    "answer",
    "ask_next",
    "clarify",
    "repeat_question",
    "answer_user_question",
    "redirect_off_topic",
    "acknowledge_off_topic",
    "consent_yes",
    "decline_mid_survey_continue",
    "hold_resume",
}

# Actions that move the survey FORWARD into a (possibly different) slot.
# When one of these fires we may need to play the new slot's one-time
# prefix_text (e.g. the Path-B context paragraph) before the question.
# All other re-ask actions (clarify / repeat / answer_user_question /
# off-topic) stay on the SAME slot, so we never replay the prefix.
_SLOT_ADVANCE_ACTIONS = {
    "answer",
    "ask_next",
    "consent_yes",
    "decline_mid_survey_continue",
    "hold_resume",
}


# ---------------------------------------------------------------------------
# Tool definition - the only tool the LLM is allowed to request
# ---------------------------------------------------------------------------

FILL_SLOT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "fill_slot",
        "description": (
            "Update the survey state machine. Use this exactly once per assistant "
            "turn, AFTER you've decided what to say next. The runtime applies the "
            "action and advances the survey accordingly."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": (
                        "Turn type. If the participant's message answers the current "
                        "question, use a slot-advancing action ('answer', 'consent_yes', "
                        "'consent_no', 'screen_out', 'end_session') even when they also "
                        "asked something. Use 'answer_user_question' only when they "
                        "gave NO usable answer to the current question."
                    ),
                    "enum": [
                        "answer",
                        "ask_next",
                        "repeat_question",
                        "clarify",
                        "acknowledge_off_topic",
                        "redirect_off_topic",
                        "answer_user_question",
                        "wait",
                        "hold_start",
                        "hold_resume",
                        "person_switch_start",
                        "person_switch_resume",
                        "person_switch_refuse",
                        "language_switch",
                        "abuse_warning",
                        "opt_out_confirm",
                        "followup_request",
                        "decline_mid_survey_confirm",
                        "decline_mid_survey_continue",
                        "screen_out",
                        "end_session",
                        "consent_yes",
                        "consent_no",
                    ],
                },
                "slot_id": {
                    "type": "string",
                    "description": "The slot the user just answered, or that you're now asking. Use the slot_id strings from the system prompt.",
                },
                "value": {
                    "description": "The parsed value for the slot (string or number). Must conform to the slot's response_type.",
                },
                "next_slot_id": {
                    "type": "string",
                    "description": "The slot you intend to ask next, or empty if the survey is complete.",
                },
                "language": {
                    "type": "string",
                    "enum": ["en", "es"],
                    "description": "Set when action=language_switch.",
                },
                "screen_out_reason": {
                    "type": "string",
                    "description": "Set when action=screen_out. One of: screened_out_age, screened_out_zip, screened_out_boundary, age_refused.",
                },
                "end_status": {
                    "type": "string",
                    "description": "Set when action=end_session. One of: completed, declined, declined_mid_survey, opt_out, followup_requested, user_goodbye, person_switch.",
                },
                "reply_text": {
                    "type": "string",
                    "description": (
                        "Your full text message to the participant. Use a warm, polished, "
                        "professional conversational tone. Write 1–2 short sentences max "
                        "with standard capitalization and punctuation. "
                        "React to what they actually said, then ask the next thing in "
                        "your own words. Never sound scripted. Verbatim consent only "
                        "when first asking consent."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

_TOOL_ACTIONS = set(
    FILL_SLOT_TOOL["function"]["parameters"]["properties"]["action"]["enum"]
)

# JSON schema used with vLLM's response_format={"type":"json_schema", ...}
# to FORCE the model's output to a valid fill_slot decision via guided
# decoding (outlines / xgrammar under the hood). This is the only
# reliable way to keep Qwen3-4B + --tool-invocation-parser hermes from
# emitting a perfectly-shaped human reply with NO tool envelope and
# putting the runtime into a "wrong-flow text" loop. We mirror the
# FILL_SLOT_TOOL argument schema but flatten "name"/"arguments" away
# because the LLM emits the args directly as content.
FILL_SLOT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent_summary": {
            "type": "string",
            "description": (
                "Briefly state what the participant means in this specific context. "
                "Resolve slang, typos, indirect answers, corrections, and side questions."
            ),
        },
        "answered_current_question": {
            "type": "boolean",
            "description": (
                "True when the latest message gives a usable explicit or implied answer "
                "to the current question, even if it also asks a side question."
            ),
        },
        "also_asked_question": {
            "type": "boolean",
            "description": "True when the participant also asks for information.",
        },
        "understanding_confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
            "description": (
                "Confidence in the intended meaning. Clarify only when confidence is low "
                "and the ambiguity changes the stored answer."
            ),
        },
        "action": {
            "type": "string",
            "enum": sorted(_TOOL_ACTIONS),
            "description": "What kind of turn this was.",
        },
        "slot_id": {
            "type": "string",
            "description": "Slot the participant just answered or that you are asking.",
        },
        "value": {
            "description": "Parsed answer value (string/number/null) when action=answer/consent_yes/consent_no/screen_out/end_session. MUST be null for conversational actions.",
        },
        "next_slot_id": {
            "type": "string",
            "description": "Slot you intend to ask next; empty when survey is complete.",
        },
        "language": {
            "type": "string",
            "enum": ["en", "es"],
            "description": "Set ONLY when action=language_switch.",
        },
        "screen_out_reason": {
            "type": "string",
            "description": "Set ONLY when action=screen_out.",
        },
        "end_status": {
            "type": "string",
            "description": "Set ONLY when action=end_session.",
        },
        "reply_text": {
            "type": "string",
            "description": (
                "Natural chat message — warm, concise, and professional. "
                "Reaction + next question in one flowing message when advancing."
            ),
        },
    },
    "required": [
        "intent_summary",
        "answered_current_question",
        "also_asked_question",
        "understanding_confidence",
        "action",
        "reply_text",
    ],
}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

_LEGACY_FORBIDDEN_PERSONA_NAMES = ("vera", "ana")

_LEGACY_PERSONA_INTRO_RE = re.compile(
    r"(?i)"
    r"(?:"
    r"\b(?:hi|hey|hello)[,!\s]+(?:i'?m|i am|this is|my name is)\s+(?:vera|ana)\b"
    r"|\b(?:i'?m|i am|this is|my name is)\s+(?:vera|ana)\b"
    r"|\b(?:soy|me llamo)\s+(?:vera|ana)\b"
    r")",
)


def _scrub_legacy_persona_names(text: str, correct_name: str) -> str:
    """Replace hallucinated legacy persona names in outbound chat."""
    out = (text or "").strip()
    if not out:
        return out
    name = (correct_name or "Sam").strip()
    if not name:
        return out
    if _LEGACY_PERSONA_INTRO_RE.search(out):
        out = _LEGACY_PERSONA_INTRO_RE.sub(
            lambda m: re.sub(r"(?i)\b(vera|ana)\b", name, m.group(0)),
            out,
        )
    for legacy in _LEGACY_FORBIDDEN_PERSONA_NAMES:
        if legacy == name.lower():
            continue
        out = re.sub(rf"(?i)\b{re.escape(legacy)}\b", name, out)
    return out

@dataclass
class SurveyState:
    """Everything the LLM needs to know about the session so far."""

    session_id: str
    participant_name: str
    participant_contact: Optional[str]
    config: dict
    language: str = "en"
    consent: Optional[str] = None
    current_slot: Optional[str] = None
    slots: dict[str, Any] = field(default_factory=dict)
    branch_facts: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)

    on_hold: bool = False
    hold_started_at: Optional[float] = None
    hold_kind: Optional[str] = None
    person_switch_attempted: bool = False
    person_switch_locked: bool = False
    language_switch_used: bool = False

    abuse_strikes: int = 0
    off_topic_strikes: int = 0
    consent_retries: int = 0
    language_pick_retries: int = 0
    # How many consecutive turns we have had to clarify / re-ask /
    # redirect on the CURRENT slot without getting a usable answer.
    # Surfaced to the LLM so it escalates its WORDING instead of looping
    # the same canned line. Reset to 0 whenever the slot is answered and
    # advances. reask_tracked_slot scopes the counter to one slot.
    times_reasked_current_slot: int = 0
    reask_tracked_slot: Optional[str] = None
    # Consecutive turns where the Stage-2 LLM request hard-failed (HTTP error,
    # timeout, unparseable output). Reset to 0 on any turn that produces a
    # usable decision. If this climbs we MUST stop re-asking the same slot
    # (which just re-fails and loops) and force forward progress instead.
    consecutive_llm_errors: int = 0

    # Wall-clock when the session/agent started, so the model can be honest about
    # how long things are taking vs the duration we promised the participant.
    started_at: float = field(default_factory=time.time)
    last_user_at: float = field(default_factory=time.time)
    last_assistant_at: float = field(default_factory=time.time)
    last_dead_air_poke_at: float = 0.0
    dead_air_pokes: int = 0
    pending_decline_confirmation: bool = False
    # Consecutive turns where participant text produced no usable words.
    # Reset to 0 on any usable message.
    unclear_message_streak: int = 0
    # Set true after we ask whether the participant can continue, so the LLM
    # interprets the next real reply as a
    # continue/stop decision instead of a survey answer.
    pending_unclear_continue_confirmation: bool = False
    # Set true after we ANSWER a participant's in-scope question and then ask a
    # brief "does that clear it up - okay to keep going?" confirmation INSTEAD
    # of immediately re-asking the survey question. The participant's NEXT reply is
    # interpreted as their answer to THAT confirmation (continue / ask again /
    # stop), not as a survey answer. Captured into the per-turn snapshot then
    # cleared; re-set whenever we answer another question.
    pending_satisfaction_confirmation: bool = False
    satisfaction_confirm_slot: Optional[str] = None
    # Consecutive turns where the participant asked a question / deviated instead of
    # engaging with the survey. Resets the moment they re-engage (answer or ask
    # to continue). After limits.max_user_question_deviations we wrap up warmly
    # - the participant clearly isn't comfortable taking the survey right now.
    consecutive_user_questions: int = 0
    # Slots whose one-time prefix_text (Path-B context paragraph, etc.)
    # has already been reply. Stops us from playing the same context
    # block twice if the slot gets re-asked / clarified.
    prefix_played: set = field(default_factory=set)

    is_done: bool = False
    final_status: Optional[str] = None
    final_error: Optional[str] = None

    def append_user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})
        self.last_user_at = time.time()
        # Real user speech resets the dead-air retry counter so a single
        # earlier silence doesn't end the session later.
        self.dead_air_pokes = 0
        self.last_dead_air_poke_at = 0.0

    def append_assistant(self, text: str) -> None:
        self.history.append({"role": "assistant", "content": text})
        self.last_assistant_at = time.time()

    def recent_turns(self, n: int = 10) -> list[dict[str, str]]:
        return self.history[-n:]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class SurveyAgent:
    def __init__(self, session_id: str, participant_name: str, participant_contact: Optional[str]):
        cfg = load_survey_config()
        self.state = SurveyState(
            session_id=session_id,
            participant_name=participant_name,
            participant_contact=participant_contact,
            config=cfg,
            slots={s["id"]: None for s in cfg.get("survey_slots", [])},
        )
        self.llm = LocalLLM()
        self.limits = cfg.get("limits", {})
        self.runtime_cfg = cfg.get("runtime", {})
        self.persona = cfg.get("persona", {})
        self.verbatim = cfg.get("verbatim_text", {})
        self.system_prompt = _build_system_prompt(cfg)
        self._pending_recovery_text: Optional[str] = None
        # Metadata about the last time Stage 2 actually emitted an
        # explanatory answer (action in _CONVERSATIONAL_ACTIONS_NO_VALUE,
        # participant-facing text reply). Used by _is_repeated_explanation
        # to suppress ONLY a true second answer to the same question on
        # the same active slot - never to suppress the first answer
        # just because the opener happens to share words with it.
        # Keys: slot_id, user_text_canon, response_canon, action, at.
        self._last_explanation_meta: Optional[dict[str, Any]] = None
        # Per-turn flags. ``_turn_committed`` flips True the moment a turn has
        # either mutated survey state or begun producing participant-facing speech.
        # Until then the turn is pure "thinking" (reads + the LLM await) and
        # ``_turn_llm_deadline`` bounds total LLM time for the turn
        # (see _llm_budget_exhausted).
        self._turn_committed: bool = True
        self._turn_llm_deadline: float = 0.0
        session_store.start_session(
            session_id=session_id,
            config=cfg,
            participant_name=participant_name,
        )
        self._set_current_slot("language_pick")

    # ------------------------------------------------------------------ public
    @property
    def is_done(self) -> bool:
        return self.state.is_done

    @property
    def language(self) -> str:
        return self.state.language

    @property
    def is_waiting_for_holder(self) -> bool:
        """True when we're in hold-mode and should ignore non-wake-word input."""
        return self.state.on_hold

    def is_wake_word(self, text: str) -> bool:
        """Used by the runtime when in hold-mode to decide whether to wake."""
        normalised = (text or "").strip().lower()
        if not normalised:
            return False
        words = self.runtime_cfg.get("wake_words") or []
        return any(w in normalised for w in words)

    def is_filler_only(self, text: str) -> bool:
        normalised = (text or "").strip().lower()
        if not normalised:
            return True
        fillers = self.runtime_cfg.get("filler_only_utterances") or []
        if normalised in fillers:
            return True
        # input parser routinely returns trailing punctuation ("Um.", "Mm-hmm.",
        # "Uh,") and sometimes splits a single filler across spaces.
        # Compare against a punctuation-stripped + space-collapsed form
        # so "Um." / "uh-huh" / "  hmm  " all match the filler list too.
        stripped = re.sub(r"[^a-z0-9\s-]", "", normalised)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        if stripped in fillers:
            return True
        return False

    def contains_abuse(self, text: str) -> bool:
        normalised = (text or "").lower()
        if not normalised:
            return False
        for needle in self.runtime_cfg.get("abuse_substrings") or []:
            if needle and needle in normalised:
                return True
        return False

    @staticmethod
    def _explicit_end_session_request(text: str) -> bool:
        low = re.sub(r"[^a-z0-9áéíóúüñ']+", " ", (text or "").lower()).strip()
        return bool(
            re.search(
                r"\b(?:end|stop|cancel|quit)\s+(?:this|the|my)?\s*(?:survey|chat)\b|"
                r"\bi(?:'?m| am)\s+done\b|\bleave\s+me\s+alone\b|"
                r"\bdon'?t\s+(?:contact|message|ask)\s+me\b|"
                r"\bi\s+(?:do\s+not|don'?t)\s+want\s+to\s+continue\b|"
                r"\b(?:termina|termine|det[eé]n|para)\s+(?:esta|la)?\s*(?:encuesta|conversaci[oó]n)\b|"
                r"\bd[eé]jame\s+en\s+paz\b",
                low,
            )
        )

    @staticmethod
    def _explicit_question_refusal(text: str) -> bool:
        low = re.sub(r"\s+", " ", (text or "").lower()).strip()
        return bool(
            re.search(
                r"\b(?:i\s+)?(?:won'?t|will\s+not|refuse\s+to)\s+answer\b|"
                r"\b(?:prefer|rather)\s+not\s+(?:to\s+)?answer\b|"
                r"\bskip\s+(?:this|that|the)?\s*(?:question)?\b|"
                r"\bstop\s+asking\s+(?:me\s+)?(?:the\s+)?same\s+questions?\b|"
                r"\bstop\s+(?:wasting\s+my\s+time\s+)?asking\s+(?:me\s+)?"
                r"(?:the\s+)?same\s+questions?\s+(?:over\s+and\s+over(?:\s+again)?|again)\b",
                low,
            )
        )

    @staticmethod
    def _is_open_hypothesis_answer(slot_id: Optional[str], text: str) -> bool:
        """Recognize a participant's theory as an answer to the District-role
        open question, even when they phrase that theory as a question."""
        if slot_id != "q4_no_open":
            return False
        low = re.sub(r"\s+", " ", (text or "").lower()).strip()
        return bool(
            re.search(
                r"\b(?:help|helps|helping|support|supports|supporting|assist|assists|"
                r"assistance|assitance|serve|serves|provide|provides)\b.*"
                r"\b(?:veterans?|military|community|families)\b|"
                r"\b(?:veterans?|military|community)\b.*"
                r"\b(?:help|support|assist|assistance|services?|programs?)\b",
                low,
            )
        )

    def _mark_slot_skipped(self, slot_id: Optional[str]) -> bool:
        if not slot_id or slot_id in {"language_pick", "consent", "q1_age", "q2_zip", "q2a_boundary"}:
            return False
        slot = self._slot_definition(slot_id)
        if not slot:
            return False
        response_type = str(slot.get("response_type") or "")
        allowed = (self.state.config.get("response_types") or {}).get(response_type)
        if isinstance(allowed, list) and "prefer_not" in allowed:
            value = "prefer_not"
        elif isinstance(allowed, list) and "not_sure" in allowed:
            value = "not_sure"
        else:
            value = "prefer_not_to_answer"
        self.state.slots[slot_id] = value
        session_store.update_field(self.state.session_id, slot_id, value)
        session_store.add_note(self.state.session_id, f"slot {slot_id} skipped by participant")
        return True

    # ------------------------------------------------------------------ openers
    async def opener(self) -> AsyncIterator[tuple[str, str]]:
        """Emit the first turn via the LLM (language pick)."""
        opener_lang = "es" if (self.state.language or "").startswith("es") else "en"
        name = self._persona_name()
        org = self.persona.get("organization") or "Clovis Veterans Memorial District"
        task = (
            f"Write the OPENING text for this survey chat thread.\n"
            f"You are {name} from {org}.\n"
            "Greet briefly in a warm, polished conversational style and ask if they want English or Spanish.\n"
            "1-2 short sentences. Do not mention Vera or any other name."
        )
        intro = await self._compose_participant_line_via_llm(task=task, retries=3)
        if not intro:
            intro = self._language_pick_prompt(opener_lang)
        if not intro:
            intro = "Hi, I'm Sam with the Clovis Veterans Memorial District survey. English or Spanish?"

        self.state.append_assistant(intro)
        session_store.log_turn(self.state.session_id, "assistant", intro, intent=f"opener_{opener_lang}")
        yield (intro, opener_lang)

    # ------------------------------------------------------------------ user turn
    def _render_prompt_template(self, text: str) -> str:
        raw = (text or "").strip()
        if not raw:
            return ""
        name = (
            self.persona.get("name")
            or self.persona.get("name_female")
            or self.persona.get("name_male")
            or "the operator"
        )
        org = self.persona.get("organization") or "the District"
        try:
            return raw.format(name=name, organization=org).strip()
        except (KeyError, IndexError, ValueError):
            return (
                raw.replace("{name}", str(name))
                .replace("{organization}", str(org))
                .strip()
            )

    def _language_pick_prompt(self, language: Optional[str] = None) -> str:
        lang = (language or self.language or "en").strip().lower()
        language_pick = self.state.config.get("language_pick") or {}
        template = (
            language_pick.get(f"prompt_{lang}")
            or language_pick.get("prompt_en")
            or ""
        )
        if not template:
            name = self.persona.get("name") or "Sam"
            org = self.persona.get("organization") or "the District"
            template = (
                f"hey! i'm {name} — quick community survey for {org}. "
                "english or spanish?"
            )
        return self._render_prompt_template(template)

    def _persona_name(self) -> str:
        return (
            self.persona.get("name")
            or self.persona.get("name_female")
            or self.persona.get("name_male")
            or "Sam"
        )

    def _participant_facing_text(self, text: str) -> str:
        text = _scrub_legacy_persona_names(text, self._persona_name())
        # Identity disclosure must not depend only on prompt compliance.
        text = re.sub(
            r"\b(?:a|just a)\s+real\s+(?:human\s+)?person\b",
            "an automated survey assistant",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\b(?:i(?:'m| am)\s+human|i(?:'m| am)\s+not\s+(?:a\s+)?(?:bot|ai))\b",
            "I'm an automated survey assistant, not a human",
            text,
            flags=re.IGNORECASE,
        )
        return text

    @staticmethod
    def _asks_about_automation_identity(text: str) -> bool:
        normalized = re.sub(r"[^a-záéíóúüñ]+", " ", (text or "").lower()).strip()
        patterns = (
            r"\bare you (?:a )?(?:human|person|real person|bot|robot|ai)\b",
            r"\bis this (?:a )?(?:human|person|real person|bot|robot|ai|automated)\b",
            r"\bam i (?:talking|speaking|chatting) (?:to|with) (?:a )?(?:human|person|bot|robot|ai)\b",
            r"\beres (?:un |una )?(?:humano|humana|persona|bot|robot|ia)\b",
            r"\b(?:esto|esta encuesta) es (?:un |una )?(?:bot|robot|ia|automatizada)\b",
        )
        return any(re.search(pattern, normalized) for pattern in patterns)

    def _automation_identity_reply(self) -> str:
        name = self._persona_name()
        question = self._current_slot_question_text().strip()
        if (self.language or "en").lower().startswith("es"):
            disclosure = f"Soy {name}, un asistente automatizado de encuestas, no una persona."
        else:
            disclosure = f"I'm {name}, an automated survey assistant, not a human."
        return f"{disclosure} {question}".strip()

    def _llm_compose_system_prompt(self, language: Optional[str] = None) -> str:
        name = self._persona_name()
        org = (
            self.persona.get("organization")
            or self.persona.get("organization_short")
            or "the District"
        )
        lang = (language or self.language or "en").strip().lower()
        lang_name = "Spanish" if lang.startswith("es") else "English"
        return (
            f"You are {name}, an automated survey assistant texting for {org}. "
            f"Reply in {lang_name} only. "
            "Never claim to be human or a real person. If asked, plainly say that you are automated. "
            f"Your name is {name} — never Vera, Ana, or any other name. "
            "Write one short, polished conversational message with standard capitalization. "
            "Avoid slang and overly familiar filler. Plain text only — no JSON, no tools."
        )

    async def _compose_participant_line_via_llm(
        self,
        *,
        task: str,
        max_tokens: int = 140,
        temperature: float = 0.65,
        retries: int = 3,
    ) -> str:
        """Generate one outbound chat line through the LLM (retries on failure)."""
        if self._llm_budget_exhausted(2.0):
            logger.warning(
                "[agent] LLM compose skipped - budget session_id=%s",
                self.state.session_id,
            )
            return ""
        system = self._llm_compose_system_prompt()
        last_err = ""
        for _ in range(max(1, retries)):
            try:
                result = await asyncio.wait_for(
                    self.llm.chat_blocking(
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": task},
                        ],
                        max_tokens=max_tokens,
                        temperature=temperature,
                        disable_thinking=True,
                    ),
                    timeout=max(2.0, self._llm_time_left()),
                )
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
                continue
            if result.get("error"):
                last_err = str(result["error"])
                continue
            raw = self._strip_think((result or {}).get("text") or "").strip()
            if raw[:1] in "{[" or "fill_slot" in raw or '"action"' in raw:
                salvaged = self._extract_reply_from_json(raw)
                raw = salvaged or ""
            raw = self._strip_help_desk_offers(raw).strip().strip('"').strip()
            if raw:
                return self._participant_facing_text(raw)
        logger.warning(
            "[agent] LLM compose failed session_id=%s err=%s",
            self.state.session_id,
            last_err,
        )
        return ""

    async def _compose_recovery_via_llm(
        self,
        *,
        action: str,
        pre_action_slot: Optional[str] = None,
        pre_action_question: str = "",
        partial_value: str = "",
        user_text: str = "",
    ) -> str:
        slot = pre_action_slot or self.state.current_slot
        question = (pre_action_question or self._current_slot_question_text() or "").strip()
        hint = ""
        if action == "clarify" and slot and question:
            hint = self._clarify_reask_for_slot(slot, question, partial_value=partial_value or None)
        if not hint:
            hint = self._compose_safe_recovery_for_action(
                action=action,
                pre_action_slot=pre_action_slot,
                pre_action_question=pre_action_question,
            )
        if action == "answer_user_question":
            hint = hint or self._continue_confirm_line()
        consent_exact = ""
        if slot == "consent" or self.state.current_slot == "consent":
            cq = self._consent_question(self.language)
            if cq:
                consent_exact = f"\nInclude this consent wording exactly: {cq!r}"
        task = (
            f"Write the next survey chat message.\n"
            f"Situation: {action}\n"
            f"Current slot: {slot}\n"
            f"Question to return to: {question!r}\n"
            f"{consent_exact}\n"
        )
        if partial_value:
            task += f"Partial value received: {partial_value!r}\n"
        if user_text:
            task += f"Participant said: {user_text!r}\n"
        if hint:
            task += f"Meaning to convey (rephrase naturally): {hint!r}\n"
        task += "One short, polished conversational message; end with ? if you are asking something."
        return await self._compose_participant_line_via_llm(task=task, retries=3)

    async def _llm_followup_from_hint(
        self,
        *,
        hint: str,
        slot_id: Optional[str] = None,
        lead_in: str = "",
    ) -> str:
        slot = slot_id or self.state.current_slot or ""
        consent_exact = ""
        if slot == "consent" or self.state.current_slot == "consent":
            cq = self._consent_question(self.language)
            if cq:
                consent_exact = f"\nConsent wording MUST appear exactly: {cq!r}"
        task = (
            f"Write the next survey text message.\n"
            f"Slot: {slot}\n"
            f"{consent_exact}\n"
            f"Topic to ask about (paraphrase unless consent exact above): {hint!r}\n"
        )
        if lead_in:
            task += f"Weave in this reaction first: {lead_in!r}\n"
        task += "1-2 short, polished conversational sentences."
        composed = await self._compose_participant_line_via_llm(task=task, retries=3)
        if composed:
            return composed
        if not self._llm_budget_exhausted(1.0):
            composed = await self._compose_participant_line_via_llm(
                task=f"Ask the participant about this in your own words: {hint!r}",
                retries=2,
            )
            if composed:
                return composed

        # The primary model may have consumed the whole turn budget before this
        # optional wording pass. Never drop the next survey question in that
        # case. The hint is runtime-selected for the correct slot, and lead_in
        # carries any factual answer already prepared for the participant.
        fallback = f"{lead_in.strip()} {hint.strip()}".strip()
        return self._participant_facing_text(_dedupe_repeated_ack_sentence(fallback))

    async def _emit_recovery_line(
        self,
        *,
        action: str,
        pre_action_slot: Optional[str],
        pre_action_question: str,
        intent: str,
        partial_value: str = "",
        user_text: str = "",
    ) -> AsyncIterator[tuple[str, str]]:
        recovery = await self._compose_recovery_via_llm(
            action=action,
            pre_action_slot=pre_action_slot,
            pre_action_question=pre_action_question,
            partial_value=partial_value,
            user_text=user_text,
        )
        if not recovery:
            return
        self.state.append_assistant(recovery)
        session_store.log_turn(
            self.state.session_id, "assistant", recovery, intent=intent
        )
        yield (recovery, self.language)

    def _virtual_slot_definition(self, slot_id: str) -> Optional[dict[str, Any]]:
        if slot_id == "language_pick":
            return {
                "id": "language_pick",
                "response_type": "language_choice",
                "question_text_en": self._language_pick_prompt("en"),
                "question_text_es": self._language_pick_prompt("es"),
                "allowed_values": ["en", "es"],
            }
        if slot_id == "consent":
            return {
                "id": "consent",
                "response_type": "yes_no",
                "question_text_en": self._consent_prompt("en"),
                "question_text_es": self._consent_prompt("es"),
                "allowed_values": ["yes", "no"],
                "verbatim": True,
            }
        return None

    def _slot_definition(self, slot_id: Optional[str]) -> Optional[dict[str, Any]]:
        if not slot_id:
            return None
        virtual = self._virtual_slot_definition(slot_id)
        if virtual is not None:
            return virtual
        return _slot_by_id(self.state.config, slot_id)

    @staticmethod
    def _candidate_values_from_text(rt: str, text: str) -> list[Any]:
        """Propose unambiguous answer values present in the participant's words for a
        given response type. Deliberately conservative per type; the participant's
        text is the source of truth and every candidate is re-checked by
        ``candidate_is_supported_by_user_text`` afterward."""
        low = text.lower().strip()
        candidates: list[Any] = []

        if rt == "zip_code":
            m = re.search(r"\b\d{5}\b", text)
            if m:
                candidates.append(m.group(0))
            return candidates

        if rt == "language_choice":
            # An explicitly named language ("In English", "español") is as
            # unambiguous as a ZIP. Only when EXACTLY one is named, it isn't
            # negated, and it isn't the two-way menu ("English or Spanish?").
            has_en = bool(re.search(r"\b(english|ingl[eé]s)\b", low))
            has_es = bool(re.search(r"\b(spanish|espa[nñ]ol)\b", low))
            negated = bool(
                re.search(
                    r"\b(not|no|n't|don't|dont|isn't|aren't|neither|without)\b"
                    r"[\w\s]{0,12}\b(english|ingl[eé]s|spanish|espa[nñ]ol)\b",
                    low,
                )
            )
            asks_either = " or " in low and has_en and has_es
            if not negated and not asks_either:
                if has_en and not has_es:
                    candidates.append("en")
                elif has_es and not has_en:
                    candidates.append("es")
            return candidates

        if rt in {"yes_no", "yes_no_unsure", "yes_no_prefer_not"}:
            # Only when the answer LEADS the utterance ("Yes, but why...",
            # "No, though I don't get it") - the answered-in-one-breath shape.
            # A token buried later or inside set phrases ("no idea", "no
            # problem") is NOT an answer, so we refuse those to avoid mis-
            # filling - especially destructive consent="no".
            head = low.lstrip(" ,.-")
            unsure_markers = (
                "not sure", "don't know", "dont know", "do not know",
                "no idea", "no clue", "unsure", "not certain",
            )
            no_phrases = (
                "no idea", "no clue", "no problem", "no worries", "no doubt",
                "no wait", "no hold on", "no hang on", "no but wait",
            )
            if rt == "yes_no_unsure" and any(m in low for m in unsure_markers):
                candidates.append("not_sure")
            elif re.match(r"^(yes|yeah|yep|yup|sure|absolutely|definitely|of course)\b", head):
                candidates.append("yes")
            elif re.match(
                r"^(no|nope|nah|not really|i don'?t think so|i do not think so)\b",
                head,
            ) and not any(
                head.startswith(p) for p in no_phrases
            ):
                candidates.append("no")
            return candidates

        if rt in {"scale_sentiment", "scale_confidence"}:
            # Explicit, multi-word level phrases only - these don't collide with
            # ordinary conversation the way a bare "yes"/"no" can.
            unsure_markers = (
                "not sure",
                "not certain",
                "don't know",
                "dont know",
                "do not know",
                "no idea",
                "unsure",
                "no sé",
                "no se",
                "no estoy seguro",
                "no estoy segura",
            )
            if any(marker in low for marker in unsure_markers):
                return ["not_sure"]
            if rt == "scale_sentiment":
                numeric_match = re.search(
                    r"\b(?:i(?:'d|d)?\s+say|i\s+would\s+say|i(?:'d|d)?\s+give\s+it|"
                    r"i\s+would\s+give\s+it|rate(?:\s+it)?|rating(?:\s+is)?)\s+"
                    r"(?:like\s+)?(?:a\s+)?(10|[0-9])\b",
                    low,
                )
                if not numeric_match and re.fullmatch(r"\s*(10|[0-9])\s*", low):
                    numeric_match = re.match(r"\s*(10|[0-9])", low)
                if numeric_match:
                    rating = int(numeric_match.group(1))
                    if rating <= 1:
                        return ["very_negative"]
                    if rating <= 4:
                        return ["negative"]
                    if rating == 5:
                        return ["neutral"]
                    if rating <= 8:
                        return ["positive"]
                    return ["very_positive"]
                phrase_map = {
                    "very positive": "very_positive",
                    "very happy": "very_positive",
                    "really positive": "very_positive",
                    "amazing": "very_positive",
                    "positive": "positive",
                    "postive": "positive",
                    "postiive": "positive",
                    "possitive": "positive",
                    "neutral": "neutral",
                    "very negative": "very_negative",
                    "very unhappy": "very_negative",
                    "really negative": "very_negative",
                    "negative": "negative",
                }
            else:
                phrase_map = {
                    "a great deal": "a_great_deal",
                    "very confident": "a_great_deal",
                    "really confident": "a_great_deal",
                    "extremely confident": "a_great_deal",
                    "a fair amount": "a_fair_amount",
                    "somewhat confident": "a_fair_amount",
                    "fairly confident": "a_fair_amount",
                    "pretty confident": "a_fair_amount",
                    "not much": "not_much",
                    "not very confident": "not_much",
                    "none at all": "none_at_all",
                    "not confident at all": "none_at_all",
                }
            hits: list[tuple[str, str]] = []
            for phrase, value in phrase_map.items():
                if phrase in low:
                    hits.append((phrase, value))
            # Reject "very positive" double-counting against "positive": prefer
            # the most specific (longest) phrase, and only fire when unambiguous.
            if len(hits) == 1:
                candidates.append(hits[0][1])
            elif len(hits) > 1:
                # Keep only matches whose PHRASE isn't a substring of a longer
                # match. Comparing canonical values here used to leave both
                # "positive" and "very_positive" active.
                specific_values = {
                    value
                    for phrase, value in hits
                    if not any(
                        phrase != other_phrase and phrase in other_phrase
                        for other_phrase, _ in hits
                    )
                }
                if len(specific_values) == 1:
                    candidates.append(next(iter(specific_values)))
            return candidates

        return candidates

    def _derive_answer_candidate_from_text(
        self, slot_def: Optional[dict[str, Any]], user_text: str
    ) -> Optional[Any]:
        """Derive a slot value from the participant's OWN words for the active slot,
        but ONLY when it is unambiguous and genuinely present in their speech
        (validated by ``candidate_is_supported_by_user_text``). This is the
        deterministic backstop for the "answered AND asked in one breath" case
        where the model picks a no-advance conversational action and drops the
        value. Returns the coerced value or ``None`` when nothing safe parses.

        Works for EVERY slot type, so a participant can answer any question and tack
        on a follow-up without the runtime re-asking what they just answered.
        The guards below keep it safe: it never fires on a stray answer-token
        buried inside a question ("No, why do you need my zip?", "No idea what
        that is"), which is what would otherwise mis-fill a slot."""
        if not slot_def:
            return None
        rt = str(slot_def.get("response_type") or "").strip()
        slot_id = slot_def.get("id")
        text = (user_text or "").strip()
        if not text or not rt:
            return None
        # "No, but like..." and "No, I mean..." commonly reject or repair
        # the prior conversational turn rather than answer a yes/no survey
        # question. Do not promote that discourse marker into a screening
        # answer, especially when the participant is repeating a side question.
        if rt in {"yes_no", "yes_no_unsure", "yes_no_prefer_not"}:
            discourse_repair = re.match(
                r"^(?:no|nah|nope)\b\s*[,;:.-]?\s*"
                r"(?:but\s+like|i\s+mean|i\s+meant|what\s+i\s+mean|wait|"
                r"listen|the\s+one\s+before|the\s+previous|not\s+this|"
                r"not\s+that)\b",
                text,
                re.IGNORECASE,
            )
            if discourse_repair:
                return None
        if rt == "open_text":
            low = text.lower().strip()
            refusal_markers = (
                "i told you already",
                "already told you",
                "shut up",
                "stop asking",
                "i won't tell",
                "i wont tell",
                "not telling",
            )
            if (
                any(marker in low for marker in refusal_markers)
                or self._is_navigation_or_meta_utterance(text)
            ):
                return None
            if self._is_direct_question_utterance(text) and not self._is_open_hypothesis_answer(
                slot_id, text
            ):
                return None
            if self.is_filler_only(text) or self.contains_abuse(text):
                return None
            word_count = len(re.findall(r"\b[\w']+\b", text))
            if word_count < 2 and len(text) < 8:
                return None
            return text
        candidates: list[Any] = self._candidate_values_from_text(rt, text)
        for cand in candidates:
            if not candidate_is_supported_by_user_text(cand, text, rt, slot_id):
                continue
            try:
                coerced = _coerce_slot_value(
                    cand, slot=slot_def, config=self.state.config
                )
            except Exception:
                coerced = None
            if coerced is not None:
                return coerced
        return None

    @staticmethod
    def _navigation_steps_requested(text: str) -> int:
        """Return how many completed survey questions the participant wants
        to revisit. This is intentionally narrow so ordinary mentions of a
        prior topic do not move the state machine."""
        low = re.sub(r"\s+", " ", (text or "").lower()).strip()
        if not low:
            return 0
        if re.search(
            r"\b(?:last|previous)\s+two\s+questions?\b|"
            r"\btwo\s+(?:questions?\s+)?(?:back|before)\b",
            low,
        ):
            return 2
        if re.search(
            r"\bprevious\s+question\b|\blast\s+question\b|"
            r"\bquestion\s+(?:right\s+)?before\b|\bthe\s+one\s+before\b|"
            r"\bgo\s+back\b",
            low,
        ):
            return 1
        return 0

    @classmethod
    def _is_navigation_or_meta_utterance(cls, text: str) -> bool:
        low = re.sub(r"\s+", " ", (text or "").lower()).strip()
        if not low:
            return False
        if cls._navigation_steps_requested(low):
            return True
        return bool(
            re.search(
                r"\b(?:you\s+)?already\s+asked\b|"
                r"\basked\s+this\s+(?:question|uestion)\b|"
                r"\bask\s+it\s+again\b|\brepeat\s+(?:it|that|the question)\b|"
                r"\bi\s+(?:didn'?t|didnt)\s+answer\b|"
                r"\b(?:read|look at)\s+what\s+i\s+said\b|"
                r"\bi\s+(?:already\s+)?(?:told|answered)\s+you\b|"
                r"\bi\s+said\b",
                low,
            )
        )

    def _navigation_plan_for_text(self, text: str) -> tuple[Optional[str], list[str]]:
        steps = self._navigation_steps_requested(text)
        if steps <= 0:
            return (None, [])
        ordered = [
            str(slot.get("id"))
            for slot in self.state.config.get("survey_slots", [])
            if slot.get("id") and _slot_is_askable(slot, self.state)
        ]
        current = self.state.current_slot
        if current in ordered:
            current_index = ordered.index(str(current))
        elif current == "closeout_link_request":
            current_index = len(ordered)
        else:
            return (None, [])
        target_index = current_index - steps
        if target_index < 0 or target_index >= len(ordered):
            return (None, [])
        revisit = ordered[target_index:current_index]
        return (ordered[target_index], revisit)

    def _handle_navigation_request(self, text: str) -> str:
        target, revisit = self._navigation_plan_for_text(text)
        if not target:
            return ""
        for slot_id in revisit:
            self.state.slots[slot_id] = None
            session_store.update_field(self.state.session_id, slot_id, None)
        self._set_current_slot(target)
        self.state.times_reasked_current_slot = 0
        self.state.reask_tracked_slot = target
        question = self._slot_question_text_for(target, self.language)
        if not question:
            return ""
        logger.info(
            "[navigation] session_id=%s requested_steps=%s target_slot=%r "
            "cleared_slots=%r user_text=%r",
            self.state.session_id,
            self._navigation_steps_requested(text),
            target,
            revisit,
            text,
        )
        return f"Of course — {question}"

    @staticmethod
    def _confirm_phrase_for_value(
        slot_def: Optional[dict[str, Any]], value: Any
    ) -> str:
        """A tiny, natural confirmation that rides along when we promote a
        mixed answer+question turn to an answer, so the participant sees their
        value reflected back ("Got it, 93611.") rather than it being filled
        silently. Only emitted for concrete reply values (ZIP); for yes/no
        and scales the move-on acknowledgement already covers it."""
        if value is None:
            return ""
        rt = str((slot_def or {}).get("response_type") or "").strip()
        if rt == "zip_code" and str(value).isdigit():
            return f"Got it, {value}."
        return ""

    def _maybe_promote_conversational_to_answer(
        self,
        *,
        tool_call: Optional[dict[str, Any]],
        pre_action_slot: Optional[str],
        user_text: str,
    ) -> Optional[dict[str, Any]]:
        """Return a rewritten tool_call (action=answer) when the model emitted a
        no-advance conversational action but the participant's words actually contain
        a valid answer for the active slot. Otherwise return ``None`` (leave the
        model's decision untouched)."""
        if not tool_call:
            return None
        action = _tool_action_from_payload(tool_call)
        if action not in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE:
            return None
        args = dict(tool_call.get("arguments") or {})
        existing_value = args.get("value")
        if existing_value is not None and str(existing_value).strip() != "":
            return None
        slot_id = pre_action_slot or self.state.current_slot
        if not slot_id:
            return None
        slot_def = self._slot_definition(slot_id)
        coerced = self._derive_answer_candidate_from_text(slot_def, user_text)
        if coerced is None:
            return None
        reply = str(args.get("reply_text") or "").strip()
        confirm = self._confirm_phrase_for_value(slot_def, coerced)
        if confirm and str(coerced).lower() not in reply.lower():
            reply = f"{confirm} {reply}".strip() if reply else confirm
        new_args = dict(args)
        new_args["action"] = "answer"
        new_args["slot_id"] = slot_id
        new_args["value"] = coerced
        new_args["reply_text"] = reply
        return {"name": "fill_slot", "arguments": new_args}

    def _fallback_tool_call_from_user_answer(self, user_text: str) -> Optional[dict[str, Any]]:
        """Recover obvious answers only after the LLM returns empty or fails.

        The normal path still sends the turn to the LLM first. This fallback
        keeps the survey from getting stuck re-asking a slot when the user gave
        an unambiguous language, yes/no, or ZIP answer and the model produced no
        usable decision.
        """
        slot_id = self.state.current_slot
        if not slot_id:
            return None
        slot_def = self._slot_definition(slot_id)
        value = self._derive_answer_candidate_from_text(slot_def, user_text)
        if value is None:
            return None
        reply = self._confirm_phrase_for_value(slot_def, value)
        if not reply:
            reply = "Okay." if self.language == "en" else "Bien."
        return {
            "name": "fill_slot",
            "arguments": {
                "action": "answer",
                "slot_id": slot_id,
                "value": value,
                "reply_text": reply,
            },
        }

    def get_stage1_resolution_context(self) -> dict[str, Any]:
        current_slot = self.state.current_slot
        current_question = None
        response_type = None
        allowed_values: list[str] | None = None
        next_slot = None
        next_question = None
        next_prompt_is_verbatim = False

        slot = self._slot_definition(current_slot)
        if slot is not None:
            current_question = (
                slot.get(f"question_text_{self.language}")
                or slot.get("question_text_en")
                or ""
            ).strip() or None
            response_type = str(slot.get("response_type") or "").strip() or None
            allowed = slot.get("allowed_values")
            if isinstance(allowed, list):
                allowed_values = [str(v) for v in allowed]
            else:
                cfg_allowed = self.state.config.get("response_types", {}).get(response_type or "")
                if isinstance(cfg_allowed, list):
                    allowed_values = [str(v) for v in cfg_allowed]

            if current_slot:
                next_slot = self._peek_next_flow_slot_after(current_slot)
                if next_slot:
                    next_def = self._slot_definition(next_slot)
                    if next_def:
                        next_question = (
                            next_def.get(f"question_text_{self.language}")
                            or next_def.get("question_text_en")
                            or ""
                        ).strip() or None
                        next_prompt_is_verbatim = bool(next_def.get("verbatim"))

        return {
            "current_question": current_question,
            "current_slot": current_slot,
            "response_type": response_type,
            "allowed_values": allowed_values,
            "next_question": next_question,
            "next_slot": next_slot,
            "next_prompt_is_verbatim": next_prompt_is_verbatim,
            "language_pending": False,
            "consent_pending": False,
        }

    def _find_configured_question_in_text(self, text: str) -> Optional[str]:
        clean = (text or "").strip()
        if not clean:
            return None
        for q in self._configured_question_candidates():
            if _contains_verbatim_question(clean, q):
                return q
        return None

    def _configured_question_candidates(self) -> list[str]:
        candidates: list[str] = []
        seen: set[str] = set()

        def _add(q: str) -> None:
            qq = (q or "").strip()
            if not qq:
                return
            canon = _canonical_for_match(qq)
            if not canon or canon in seen:
                return
            seen.add(canon)
            candidates.append(qq)

        for slot in self.state.config.get("survey_slots", []):
            _add(str(slot.get("question_text_en") or ""))
            _add(str(slot.get("question_text_es") or ""))
        for vid in ("language_pick", "consent"):
            vslot = self._virtual_slot_definition(vid) or {}
            _add(str(vslot.get("question_text_en") or ""))
            _add(str(vslot.get("question_text_es") or ""))
        for lang in ("en", "es"):
            _add(self._consent_question(lang))
            _add(self._consent_prompt(lang))
        return candidates

    def _strip_wrong_configured_questions_from_text(self, text: str, allowed_question: str) -> str:
        clean = (text or "").strip()
        if not clean:
            return ""
        allowed = (allowed_question or "").strip()
        allowed_canon = _canonical_for_match(allowed)
        disallowed = [
            q
            for q in self._configured_question_candidates()
            if (
                _canonical_for_match(q) != allowed_canon
                and (not allowed or not _contains_verbatim_question(allowed, q))
            )
        ]
        # First pass: remove any exact configured-question substrings that
        # match a disallowed candidate (case-insensitive, whitespace tolerant).
        for q in disallowed:
            if not _contains_verbatim_question(clean, q):
                continue
            patt = re.escape(q)
            patt = patt.replace(r"\ ", r"\s+")
            clean = re.sub(patt, " ", clean, flags=re.IGNORECASE).strip()
        # Second pass: if a disallowed question still survives in a sentence,
        # drop that sentence and keep non-question explanation text.
        if clean:
            parts = re.split(r"(?<=[\.\!\?])\s+", clean)
            kept: list[str] = []
            for sent in parts:
                s = (sent or "").strip()
                if not s:
                    continue
                if any(_contains_verbatim_question(s, q) for q in disallowed):
                    continue
                kept.append(s)
            clean = " ".join(kept).strip()
        clean = re.sub(r"\s+", " ", clean).strip(" ,;")
        return clean

    def _strip_unapproved_question_sentences(self, text: str, allowed_question: str) -> str:
        clean = (text or "").strip()
        if not clean:
            return ""
        allowed = (allowed_question or "").strip()
        parts = re.split(r"(?<=[\.\!\?])\s+", clean)
        kept: list[str] = []
        for sent in parts:
            s = (sent or "").strip()
            if not s:
                continue
            if "?" in s:
                keep_q = bool(
                    allowed
                    and (
                        _contains_verbatim_question(s, allowed)
                        or _contains_verbatim_question(allowed, s)
                    )
                )
                if not keep_q:
                    continue
            kept.append(s)
        clean = " ".join(kept).strip()
        clean = re.sub(r"\s+", " ", clean).strip(" ,;")
        return clean

    def _current_slot_question_text(self) -> str:
        slot_id = self.state.current_slot
        if not slot_id:
            return ""
        slot = self._slot_definition(slot_id)
        if slot is None:
            return ""
        return (
            slot.get(f"question_text_{self.language}")
            or slot.get("question_text_en")
            or ""
        ).strip()

    def _current_slot_is_numeric(self) -> bool:
        """True when the active slot expects a number-shaped answer.

        Repeated number words like "nine nine nine nine nine" can be a
        legitimate ZIP-style response, so do not treat them as unclear text.
        """
        slot = self._slot_definition(self.state.current_slot or "")
        rt = str((slot or {}).get("response_type") or "").strip().lower()
        return any(
            k in rt
            for k in ("zip", "number", "numeric", "digit", "chat", "year", "age", "count")
        )

    @staticmethod
    def _is_degenerate_repetition(text: str) -> bool:
        """Flag a message where ONE token is repeated several times IN A ROW.

        This catches pasted/autocorrected repetitions without hardcoded phrase
        lists, so it generalises across languages. We look at the longest
        RUN of the same consecutive token:
          - run >= 4 on its own, OR
          - run >= 3 with other words around it,
        counts as degenerate. A short clean answer, or even an emphatic
        "no no no" (a run of 3 and nothing else), is NOT flagged. Digits are
        ignored here and numeric slots are exempted (a real ZIP like 99999 can
        be legitimately repetitive)."""
        toks = re.findall(r"[^\W\d_]+", (text or "").lower(), flags=re.UNICODE)
        if len(toks) < 3:
            return False
        max_run = cur = 1
        for i in range(1, len(toks)):
            cur = cur + 1 if toks[i] == toks[i - 1] else 1
            if cur > max_run:
                max_run = cur
        if max_run >= 4:
            return True
        return max_run >= 3 and len(toks) > max_run

    def _slot_question_text_for(self, slot_id: Optional[str], language: Optional[str] = None) -> str:
        if not slot_id:
            return ""
        slot = self._slot_definition(slot_id)
        if slot is None:
            return ""
        lang = (language or self.language or "en").strip().lower()
        return (
            slot.get(f"question_text_{lang}")
            or slot.get("question_text_en")
            or ""
        ).strip()

    def _safe_participant_text(
        self,
        text: str,
        *,
        pre_action_question: str = "",
    ) -> str:
        """Lightweight structural cleanup for LLM-provided participant-facing
        text. Strips ``<tool_call>``/``</tool_call>`` wrappers and any
        recoverable embedded fill_slot JSON so the participant never sees
        tool syntax. Never edits semantic content."""
        clean = (text or "").strip()
        if not clean:
            return ""
        if "fill_slot" in clean or "<tool_call>" in clean.lower():
            _, cleaned = _extract_tool_call_from_text(clean)
            clean = (cleaned or "").strip()
        # Drop trailing/leading bare tool-invocation tags if any survived.
        for token in ("<tool_call>", "</tool_call>"):
            while token in clean:
                clean = clean.replace(token, " ").strip()
        return clean

    _CONVERSATIONAL_ACTIONS_NO_VALUE = {
        "answer_user_question",
        "clarify",
        "repeat_question",
        "redirect_off_topic",
        "acknowledge_off_topic",
        "abuse_warning",
        "followup_request",
        "opt_out_confirm",
        "decline_mid_survey_confirm",
        "hold_start",
        "hold_resume",
        "person_switch_start",
        "person_switch_resume",
        "person_switch_refuse",
        # "wait" = participant is mid-thought / filler / pause. The agent
        # stays silent and lets the participant continue. No value, no
        # reply_text.
        "wait",
    }

    # Conversational actions that stay on the SAME slot and MUST end with
    # the participant input handling the active question again. The runtime always
    # appends a brief re-ask of the active question for these (deduped if
    # the LLM already asked it), so the survey never stalls waiting on the
    # model to remember to re-ask. This is deterministic turn-taking, not
    # scripted conversation: the words the participant sees are the configured
    # question, exactly like the first time it was asked.
    _REASK_AFTER_CONVERSATIONAL = {
        "answer_user_question",
        "clarify",
        "repeat_question",
        "redirect_off_topic",
        "acknowledge_off_topic",
    }

    def _is_tool_call_structurally_consistent(
        self,
        tool_call: Optional[dict[str, Any]],
        *,
        stage1_resolution: Optional[dict[str, Any]] = None,
        active_slot: Optional[str] = None,
        user_text: str = "",
    ) -> tuple[bool, str]:
        """Return ``(ok, reason)``. ``ok=False`` means the LLM emitted a
        structurally inconsistent fill_slot request - either:

        - A conversational action (answer_user_question / clarify /
          etc.) that carries a non-null ``value``, OR
        - An ``answer_user_question`` (or other no-advance conversational
          action) returned for the current slot even though Stage 1
          already supplied a valid candidate_value for that slot, i.e.
          the participant's utterance is a mixed answer + question that
          MUST advance the slot rather than loop on it.
        """
        if not tool_call:
            return True, ""
        args = tool_call.get("arguments") or {}
        action = _tool_action_from_payload(tool_call)
        if not action:
            return True, ""
        value = args.get("value")
        if (
            action in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE
            and value is not None
            and str(value).strip() != ""
        ):
            return False, f"conversational_action_with_value:{action}"
        if action == "language_switch":
            # language_switch uses `language` arg, value should be null.
            if value is not None and str(value).strip() != "":
                return False, "language_switch_with_value"
        # Mixed-candidate inconsistency: Stage 1 explicitly classified
        # this turn as MIXED_ANSWER_WITH_EXTRA AND gave a usable
        # candidate_value for the active slot, but Stage 2 chose a
        # no-advance conversational action. ONLY then is it safe to
        # treat the tool invocation as inconsistent and ask the repair path
        # to apply the candidate; otherwise (USER_QUESTION, UNCLEAR,
        # ...) candidate_value is meaningless and a stray Stage 1
        # hallucination must not advance the slot. This check is
        # purely structural - it never inspects raw user_text.
        if action in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE:
            # A conversational, no-advance action (answer_user_question /
            # clarify / etc.) carrying a null value is always structurally
            # consistent - we trust the LLM's reply turn as-is. The runtime
            # already stays on the active slot regardless of the LLM's slot_id.
            #
            # We intentionally NO LONGER force-advance the slot when Stage 1
            # classified the turn as MIXED_ANSWER_WITH_EXTRA with an explicit
            # candidate (the participant answered AND asked in one breath). That
            # override defeated the intended CONFIRM-FIRST behaviour: on a
            # mixed turn the agent must answer the side-question, reflect the
            # answer back as a one-turn confirmation, and WAIT (see the prompt
            # rule "PARTICIPANT ANSWERED AND ASKED ... ANSWER, THEN CONFIRM"). The
            # participant confirms or corrects on the NEXT turn, and only then do we
            # apply the value and advance. Force-applying the candidate here
            # skipped that confirmation. The re-ask / escalation counters still
            # guard against any genuine loop, so trusting the conversational
            # turn is safe.
            return True, ""
        return True, ""

    async def _repair_inconsistent_tool_call(
        self,
        *,
        tool_call: dict[str, Any],
        pre_action_slot: Optional[str],
        stage1_resolution: Optional[dict[str, Any]] = None,
        user_text: str = "",
    ) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
        """Detect a structurally inconsistent tool invocation and ask the LLM
        to repair it. Inspects only tool-invocation args + slot context +
        Stage 1 resolution (LLM output, not raw user_text). Returns
        ``(repaired_tool_call_or_None, meta)`` where ``meta`` has
        ``reason`` and optional ``rejected=True``.
        """
        ok, reason = self._is_tool_call_structurally_consistent(
            tool_call,
            stage1_resolution=stage1_resolution,
            active_slot=pre_action_slot,
            user_text=user_text,
        )
        if ok:
            return None, {}
        args = dict(tool_call.get("arguments") or {})
        action = _tool_action_from_payload(tool_call)
        # ALWAYS judge the repair against the slot we are actually on, not the
        # LLM's `slot_id`. The model sometimes carries a STALE slot_id from a
        # prior turn (e.g. tags a question asked during q6 with q4). The
        # runtime only ever fills the active slot (it already overrides the
        # LLM's next_slot_id), so trusting a stale slot_id here let an echoed
        # value (valid for the OLD slot's response_type) get "applied" and
        # then rejected as wrong_slot_id - silently dropping the participant's
        # question. Anchoring to the active slot makes such an echo invalid
        # for THIS slot, so the repair correctly discards it and keeps the
        # conversational action (the question gets answered).
        slot_id = pre_action_slot or self.state.current_slot or args.get("slot_id")
        value = args.get("value")
        # Determine expected next slot if value were applied.
        expected_next_slot: Optional[str] = None
        response_type: Optional[str] = None
        slot_def = self._slot_definition(slot_id) if slot_id else None
        if slot_def is not None:
            response_type = str(slot_def.get("response_type") or "") or None
        if slot_id:
            expected_next_slot = self._peek_next_flow_slot_after(slot_id)
        # Stage 1 candidate (LLM output) is a hint for the mixed case.
        # We additionally require it to actually coerce/validate for
        # the active slot BEFORE we offer it as effective_value to
        # the repair prompt. This is purely structural - we never
        # parse raw user_text. If the candidate cannot be coerced
        # (e.g. ZIP that is not 5 digits, language that is not en/es),
        # we treat the tool invocation as a discard-the-value case instead
        # of inventing an advance.
        stage1_candidate = None
        stage1_classification = ""
        stage1_candidate_is_explicit = False
        if isinstance(stage1_resolution, dict):
            cand_raw = stage1_resolution.get("candidate_value")
            stage1_classification = str(
                stage1_resolution.get("classification") or ""
            ).strip()
            stage1_candidate_is_explicit = bool(
                stage1_resolution.get("candidate_is_explicit", False)
            )
            if (
                cand_raw is not None
                and str(cand_raw).strip() != ""
                and stage1_classification == "MIXED_ANSWER_WITH_EXTRA"
                and stage1_candidate_is_explicit
                and slot_def is not None
            ):
                try:
                    coerced = _coerce_slot_value(
                        cand_raw, slot=slot_def, config=self.state.config
                    )
                except Exception:
                    coerced = None
                response_type = str(slot_def.get("response_type") or "")
                if (
                    coerced is not None
                    and candidate_is_supported_by_user_text(
                        coerced,
                        user_text,
                        response_type,
                        pre_action_slot,
                    )
                ):
                    stage1_candidate = coerced
        # If repair is triggered by the mixed-candidate rule AND value
        # is still null on the tool invocation, the LLM clearly opted for the
        # conversational action and ignored Stage 1's candidate. Tell
        # the repair LLM to APPLY the candidate. Otherwise fall through
        # with effective_value=None so the repair LLM may discard.
        effective_value = value if value is not None else stage1_candidate
        original_reply = str(args.get("reply_text") or "").strip()
        repair_prompt = (
            "You returned an inconsistent fill_slot request. Choose ONE of:\n"
            "  A) Apply the value: return JSON with action=\"answer\" (or "
            "consent_yes/consent_no/screen_out/end_session if appropriate "
            "for the slot), value=effective_value, and "
            "next_slot_id=expected_next_slot_if_applied.\n"
            "  B) Discard the value: return JSON with the original "
            "conversational action and value=null. Use this ONLY when "
            "the value is clearly not a valid answer for the slot.\n"
            "For conversational actions, slot_id and next_slot_id must stay "
            "on the active slot, and reply_text is your short answer/"
            "clarify line PLUS your own brief paraphrased re-ask of the CURRENT "
            "question (not the verbatim configured prompt, not an earlier slot).\n"
            "When stage1_candidate_value is non-null and effective_value "
            "is valid for response_type, prefer A. Output ONE JSON "
            "object with keys exactly: action, slot_id, value, "
            "next_slot_id, reply_text. No prose.\n\n"
            f"inconsistency_reason={reason!r}\n"
            f"original_action={action!r}\n"
            f"slot_id={slot_id!r}\n"
            f"response_type={response_type!r}\n"
            f"original_value={value!r}\n"
            f"original_reply_text={original_reply!r}\n"
            f"stage1_candidate_value={stage1_candidate!r}\n"
            f"effective_value={effective_value!r}\n"
            f"expected_next_slot_if_applied={expected_next_slot!r}\n"
        )
        if self._llm_budget_exhausted(2.0):
            logger.info(
                "[agent] skipping tool_call repair - per-turn LLM budget spent "
                "session_id=%s",
                self.state.session_id,
            )
            return None, {"reason": "repair_skipped_budget", "rejected": True}
        try:
            raw = await asyncio.wait_for(
                self.llm.chat_json_blocking(
                    prompt=repair_prompt,
                    max_tokens=120,
                    system_prompt=(
                        "Return ONE JSON object only describing the corrected "
                        "fill_slot arguments. No markdown, no prose."
                    ),
                    prefer_response_format=False,
                ),
                timeout=max(1.0, self._llm_time_left()),
            )
        except Exception as exc:
            logger.warning(
                "[agent] tool_call repair LLM failed session_id=%s error=%s",
                self.state.session_id,
                exc,
            )
            return None, {"reason": f"repair_llm_error:{exc}", "rejected": True}
        if not raw:
            return None, {"reason": "repair_no_output", "rejected": True}
        try:
            data = json.loads(raw)
        except Exception:
            return None, {"reason": "repair_invalid_json", "rejected": True}
        if not isinstance(data, dict):
            return None, {"reason": "repair_not_object", "rejected": True}
        new_action = str(data.get("action") or "").strip()
        if new_action not in _TOOL_ACTIONS:
            return None, {"reason": f"repair_unknown_action:{new_action}", "rejected": True}
        new_value = data.get("value")
        # If the repair LLM chose to APPLY a value (action moved out
        # of the conversational set) but did not echo a value in its
        # JSON, fall back to the effective_value derived from Stage 1.
        if (
            new_value is None
            and new_action not in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE
            and effective_value is not None
        ):
            new_value = effective_value
        new_args = {
            "action": new_action,
            # Anchor to the active slot (slot_id was forced to pre_action_slot
            # above) so the repaired request can never inherit a stale slot_id
            # from the model and get rejected downstream.
            "slot_id": slot_id,
            "value": new_value,
            "next_slot_id": data.get("next_slot_id") or args.get("next_slot_id"),
            "reply_text": str(
                data.get("reply_text")
                if data.get("reply_text") is not None
                else args.get("reply_text")
            ),
        }
        # Preserve any unrelated args (reply_text, language, etc.).
        for k, v in args.items():
            if k not in new_args:
                new_args[k] = v
        repaired = {"name": "fill_slot", "arguments": new_args}
        ok2, reason2 = self._is_tool_call_structurally_consistent(
            repaired,
            stage1_resolution=stage1_resolution,
            active_slot=pre_action_slot,
            user_text=user_text,
        )
        if not ok2:
            return None, {"reason": f"repair_still_inconsistent:{reason2}", "rejected": True}
        return repaired, {"reason": reason}

    def _last_assistant_turn(self) -> str:
        for entry in reversed(self.state.history):
            if entry.get("role") == "assistant":
                return str(entry.get("content") or "")
        return ""

    def _is_repeated_explanation(
        self,
        *,
        candidate_text: str,
        candidate_action: str,
        active_slot: Optional[str],
        user_text: str,
    ) -> bool:
        """Return True ONLY when Stage 2 is about to replay essentially
        the same explanatory answer it just gave on the same active
        slot in response to a semantically similar user question.

        This deliberately does NOT compare against the opener or
        ordinary slot prompts - it consults explicit metadata recorded
        the LAST time we actually emitted a Stage 2 explanatory turn
        (see ``_record_explanation_emitted``). That metadata only
        exists once an explanation has been reply to the participant, so
        the FIRST real answer_user_question after the opener can never
        be suppressed by this check.
        """
        meta = self._last_explanation_meta
        if not isinstance(meta, dict):
            return False
        if meta.get("slot_id") != active_slot:
            return False
        if candidate_action not in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE:
            return False
        cand_canon = _canonical_for_match(candidate_text or "")
        prev_canon = str(meta.get("response_canon") or "")
        if not cand_canon or not prev_canon:
            return False
        if len(cand_canon) < 40:
            return False
        # Response overlap: require that the candidate response shares
        # a substantial portion of canonical content with the previous
        # answer. Pure word-set Jaccard is robust to small word-order
        # changes without ever inspecting raw user_text.
        cand_tokens = set(cand_canon.split())
        prev_tokens = set(prev_canon.split())
        if not cand_tokens or not prev_tokens:
            return False
        overlap = len(cand_tokens & prev_tokens)
        union = len(cand_tokens | prev_tokens)
        response_jaccard = overlap / union if union else 0.0
        if response_jaccard < 0.6:
            return False
        # Near-verbatim replay of the last explanation is never useful, no
        # matter what the participant just said this turn. This is the common
        # failure where the model re-pastes its previous sentence after a
        # backchannel like "okay"/"hello" (whose user text shares nothing
        # with the original question, so the similarity gate below would
        # otherwise let the repeat through). Suppress it outright and let
        # the runtime re-ask the active question instead.
        if response_jaccard >= 0.85:
            return True
        # User question similarity: only suppress when the participant is
        # essentially asking the same thing they asked the last time
        # we explained. We use canonical Jaccard on the LLM-provided
        # turn text purely as a structural similarity signal; we never
        # extract an answer value from it.
        prev_user_canon = str(meta.get("user_text_canon") or "")
        curr_user_canon = _canonical_for_match(user_text or "")
        if not prev_user_canon or not curr_user_canon:
            # No baseline user text to compare against - be conservative
            # and DO NOT suppress (better to repeat than to loop on a
            # false suppression).
            return False
        prev_user_tokens = set(prev_user_canon.split())
        curr_user_tokens = set(curr_user_canon.split())
        if not prev_user_tokens or not curr_user_tokens:
            return False
        user_overlap = len(prev_user_tokens & curr_user_tokens)
        user_union = len(prev_user_tokens | curr_user_tokens)
        user_jaccard = user_overlap / user_union if user_union else 0.0
        return user_jaccard >= 0.5

    def _record_explanation_emitted(
        self,
        *,
        slot_id: Optional[str],
        user_text: str,
        response_text: str,
        action: str,
    ) -> None:
        """Persist explicit per-turn metadata so future suppression
        checks can tell a genuine second-answer-to-the-same-question
        from a coincidental marker overlap with the opener.
        """
        self._last_explanation_meta = {
            "slot_id": slot_id,
            "user_text_canon": _canonical_for_match(user_text or ""),
            "response_canon": _canonical_for_match(response_text or ""),
            "action": action,
            "at": time.time(),
        }

    # NOTE: the curated ack pools were removed. Acknowledgement quality is owned
    # entirely by the system prompt (the model is told to ack like a human would
    # - short, calm, fitted to the participant's words). We no longer substitute a
    # fixed phrase for the model's own wording, because that rotation was what
    # made acks feel canned/deterministic.

    # Help-desk style offers the model sometimes emits when the participant
    # just greets ("Hi, how can I help you today?"). This is an OUTBOUND
    # request - we messaged them - so that framing is always wrong. We scrub
    # it from our own reply text as a safety net (never inspects the
    # participant's words).
    _HELP_DESK_OFFER_RE = re.compile(
        r"\b(?:how\s+(?:can|may)\s+i\s+(?:help|assist)\s+you|"
        r"what\s+can\s+i\s+(?:do\s+for|help)\s+you|"
        r"how\s+can\s+i\s+be\s+of\s+(?:help|assistance)|"
        r"what\s+can\s+i\s+do\s+for\s+you)\b[^.?!]*[.?!]?",
        re.IGNORECASE,
    )
    _HELP_DESK_OFFER_ES_RE = re.compile(
        r"(?:en\s+qu[ée]\s+puedo\s+ayudar(?:le|te|los|las)?|"
        r"c[óo]mo\s+puedo\s+ayudar(?:le|te)?|"
        r"qu[ée]\s+puedo\s+hacer\s+por\s+(?:usted|ti))[^.?!]*[.?!¿]?",
        re.IGNORECASE,
    )

    # The 4B sometimes tacks a language-continuation announcement onto an ack
    # ("Thanks for that, I'll continue in English.") on a mid-survey slot. The
    # language is chosen once at the start and never re-announced, so this is
    # always out of place. Scrub the clause (EN + ES) wherever it appears.
    _LANG_CONTINUE_RE = re.compile(
        r"\b(?:i(?:'ll|\s+will|\s+can)?|let's|let\s+us|we'll|we\s+will)\s+"
        r"(?:just\s+|go\s+ahead\s+and\s+)?continue\s+(?:on\s+)?in\s+"
        r"(?:english|spanish)\b[^.?!]*[.?!]?",
        re.IGNORECASE,
    )
    _LANG_CONTINUE_ES_RE = re.compile(
        r"\b(?:continuar[ée]?|seguir[ée]?|seguimos|continuamos|continúo|sigo)\s+"
        r"(?:con\s+|en\s+)?(?:ingl[ée]s|espa[ñn]ol)\b[^.?!]*[.?!¡¿]?",
        re.IGNORECASE,
    )

    # Clearly-Spanish tokens (and the ñ / inverted punctuation) that never
    # appear in an English acknowledgement. Used ONLY to catch the 4B model
    # code-switching its own reply ack into Spanish on an English request (the
    # recognizer misreads an accent as "Claro"/"Para", the model mirrors it).
    # Deliberately conservative - ambiguous shared tokens ("no", "si") are
    # excluded so a normal English ack is never misflagged.
    _WRONG_LANG_ES_RE = re.compile(
        r"(?:ñ|¿|¡|"
        r"\b(?:gracias|perfecto|perfecta|compartir|claro|bueno|buena|entiendo|"
        r"acuerdo|vale|listo|lista|tambi[eé]n|usted|ustedes|espa[ñn]ol|ingl[eé]s|"
        r"ahora|porque|c[oó]mo|d[ií]a|hola|adi[oó]s|favor|muchas|aj[aá]|eso|"
        r"genial|estupendo|comprendo|por\s+supuesto)\b)",
        re.IGNORECASE,
    )
    # Clearly-English tokens that never appear in a Spanish acknowledgement -
    # symmetric guard for a Spanish request where the model slips into English.
    _WRONG_LANG_EN_RE = re.compile(
        r"\b(?:thanks|thank\s+you|got\s+it|gotcha|sounds\s+good|alright|"
        r"appreciate|sharing|wonderful|awesome|great|perfect|sure|okay|"
        r"cool|right|understood)\b",
        re.IGNORECASE,
    )

    def _looks_wrong_language(self, text: str, target_lang: str) -> bool:
        """True when a short reply line is clearly in the OTHER language than
        the one the session is locked to. False positives are harmless here: the
        only participant is the ack-replacement path, which then swaps in a
        natural variant in the CORRECT language, so at worst one fine ack is
        traded for another. We require the wrong-language marker AND the
        absence of any right-language marker, so genuine bilingual edge cases
        (proper nouns) are left untouched."""
        t = (text or "").strip()
        if not t:
            return False
        lang = (target_lang or self.language or "en").strip().lower()
        if lang.startswith("en"):
            return bool(self._WRONG_LANG_ES_RE.search(t)) and not self._WRONG_LANG_EN_RE.search(t)
        if lang.startswith("es"):
            return bool(self._WRONG_LANG_EN_RE.search(t)) and not self._WRONG_LANG_ES_RE.search(t)
        return False

    def _strip_language_continue(self, text: str) -> str:
        if not text:
            return text
        out = self._LANG_CONTINUE_RE.sub("", text)
        out = self._LANG_CONTINUE_ES_RE.sub("", out)
        if out == text:
            return text
        out = re.sub(r"\s{2,}", " ", out)
        out = re.sub(r"^[\s,;:-]+", "", out)
        out = re.sub(r"[\s,;:-]+$", "", out).strip()
        if out and out[-1] not in ".?!":
            out += "."
        return out

    def _strip_help_desk_offers(self, text: str) -> str:
        if not text:
            return text
        out = self._HELP_DESK_OFFER_RE.sub("", text)
        out = self._HELP_DESK_OFFER_ES_RE.sub("", out)
        if out == text:
            return text
        out = re.sub(r"\s{2,}", " ", out)
        out = re.sub(r"^[\s,;:-]+", "", out)
        out = re.sub(r"[\s,;:-]+$", "", out).strip()
        # A bare greeting fragment left on its own ("Hi", "Hello") reads
        # better with light punctuation so text output does not clip it.
        if out and out[-1] not in ".?!":
            out += "."
        return out

    @staticmethod
    def _looks_like_bare_ack(text: str) -> bool:
        """A short, content-free acknowledgement (no question, very few
        words). We only rotate these - never a real answer."""
        t = (text or "").strip()
        if not t or "?" in t:
            return False
        words = re.findall(r"[^\W\d_]+", t, flags=re.UNICODE)
        return len(words) <= 5 and len(t) <= 40

    @staticmethod
    def _trim_to_brief(
        text: str,
        *,
        max_sentences: int = 2,
        max_chars: int = 240,
        preserve_trailing_question: bool = False,
    ) -> str:
        """Hard cap on how long a conversational reply (answer to a question,
        clarification) may be before we display it. The prompt asks for one short
        sentence, but a 4B model sometimes ignores that and dumps a full
        multi-sentence paragraph (e.g. re-reading the entire District blurb),
        which becomes 15-20 seconds of text output the participant is stuck listening to and
        cannot interrupt cleanly. This is a deterministic backstop: keep whole
        sentences up to the limits, never cut mid-sentence. It is generic - it
        does not look for any specific phrase, only overall length.

        ``preserve_trailing_question`` keeps the model's OWN hand-back question
        when the reply ends in one. When the model answers a participant's question
        it is told to close with a short check-in ("...does that sound good?"),
        and that closing line is the whole point of the turn - if a blunt
        sentence-count trim lops it off, the runtime is forced to staple a
        canned check-in back on (exactly the robotic double-question we want to
        avoid). With this flag we drop the MIDDLE of an over-long answer instead
        of its tail: keep the opening content sentence(s) AND the final
        question."""
        t = (text or "").strip()
        if not t:
            return t
        # Split into sentences, keeping their terminal punctuation.
        parts = re.findall(r"[^.!?]*[.!?]+|\S[^.!?]*$", t)
        parts = [p.strip() for p in parts if p.strip()]
        if not parts:
            return t
        final_question = None
        if (
            preserve_trailing_question
            and len(parts) > max_sentences
            and ("?" in parts[-1] or "\u00bf" in parts[-1])
        ):
            # Reserve the closing hand-back; fill the rest from the front.
            # Do NOT steal a sentence from the content budget for it: the
            # closing check-in is "extra", so the actual ANSWER keeps its full
            # sentence allowance. Previously we decremented max_sentences here,
            # which on a 3-sentence "intro + real answer + check-in" reply
            # dropped the MIDDLE (the real answer, e.g. an honest "I don't have
            # that exact detail") and kept only the filler intro + question.
            final_question = parts[-1]
            parts = parts[:-1]
            # Give the final question its own room on top of the content budget.
            max_chars = max_chars + len(final_question) + 1
        kept: list[str] = []
        total = 0
        for p in parts:
            if len(kept) >= max_sentences:
                break
            if kept and total + len(p) + 1 > max_chars:
                break
            kept.append(p)
            total += len(p) + 1
        if final_question is not None:
            kept.append(final_question)
        out = " ".join(kept).strip()
        return out or parts[0]

    @staticmethod
    def _strip_think(text: str) -> str:
        """Remove chain-of-thought / reasoning markup so it can never reach text output.

        Qwen3 is a reasoning model: when we request it WITHOUT the tool/guided-JSON
        grammar (e.g. the inline-answer prose pass), it emits its private
        reasoning wrapped in ``<think> ... </think>`` before the real reply. The
        server isn't running a reasoning parser on that path, so the tokens land
        in the content verbatim and get reply to the participant ("<think> Okay, the
        user asked ..."). Strip any complete ``<think>...</think>`` block, and if
        the block is left OPEN (truncated by max_tokens before ``</think>``),
        drop everything from ``<think>`` onward - it is all reasoning."""
        t = text or ""
        if "<think" not in t.lower():
            return t.strip()
        # Remove complete <think>...</think> blocks (any case, across newlines).
        t = re.sub(r"(?is)<think>.*?</think>", " ", t)
        # An unclosed/truncated <think> (no closing tag): everything from the
        # opening tag onward is reasoning - cut it off.
        t = re.sub(r"(?is)<think>.*$", " ", t)
        # Stray closing tag with no opener.
        t = re.sub(r"(?is)</think>", " ", t)
        return re.sub(r"\s{2,}", " ", t).strip()

    @staticmethod
    def _reply_ends_with_question(text: str) -> bool:
        """True when the model's participant-facing line already closes with a
        question (its own hand-back / re-ask). Used to suppress the runtime's
        deterministic check-in / re-ask staple so the participant never sees two
        questions in a row ("...does that sound good? Okay to keep going?").
        Tolerates a trailing quote/paren/space after the '?'/'¿' pair."""
        t = (text or "").strip()
        if not t:
            return False
        # Strip trailing closing punctuation/whitespace, then test last char.
        t = t.rstrip(" \t\r\n\"'')]}").rstrip()
        return t.endswith("?")

    @staticmethod
    def _reply_invites_answer(text: str) -> bool:
        """True when the model's line already hands the turn back by inviting the
        participant to respond - either it ends with a question, OR it closes with an
        imperative invitation (a "let me know / tell me / whatever comes to mind
        / go ahead" shape). A clarify or draw-a-blank nudge of this shape is a
        COMPLETE hand-back, so the runtime must NOT then staple the full slot
        question on top - that duplicate re-ask ("...what comes to mind? <pause>
        When you see the name X, what do you think it does?") is exactly the
        slot-repetition participants notice. This is deliberately distinct from a line
        that merely says something WITHOUT re-engaging (e.g. owning that the line
        glitched), where the runtime SHOULD still append a brief re-ask."""
        if SurveyAgent._reply_ends_with_question(text):
            return True
        t = (text or "").strip().lower()
        if not t:
            return False
        # Only inspect the tail so a mid-sentence "let me know" buried in a
        # longer explanation doesn't wrongly suppress a genuinely needed re-ask.
        tail = t[-90:]
        invitations = (
            "let me know",
            "tell me",
            "comes to mind",
            "go ahead",
            "feel free",
            "in your own words",
            "your thoughts",
            "whatever you",
            "share whatever",
            "déjame saber",
            "dime",
            "adelante",
            "lo que se te ocurra",
            "con tus propias palabras",
        )
        return any(p in tail for p in invitations)

    @staticmethod
    def _strip_question_sentences(text: str) -> str:
        """Drop sentences that are questions (carry '?' / '¿'), keeping the
        declarative content. Used on a composed inline answer so a trailing
        "Is there anything else you'd like to know?" doesn't cause the whole
        useful answer to be thrown away. Punctuation-based only (not cue
        words), so declarative sentences containing 'what'/'where' survive."""
        t = (text or "").strip()
        if not t:
            return ""
        parts = re.findall(r"[^.!?]*[.!?]+|\S[^.!?]*$", t)
        parts = [p.strip() for p in parts if p.strip()]
        if not parts:
            return "" if ("?" in t or "\u00bf" in t) else t
        kept = [p for p in parts if "?" not in p and "\u00bf" not in p]
        return " ".join(kept).strip()

    def _fuse_lead_in(
        self, ack: str, allowed_next_question: str, language: Optional[str]
    ) -> str:
        """Build the reaction-ONLY lead-in that gets fused onto the FRONT of the
        runtime's next prompt.

        The model very often dumps the entire next question (or the whole
        consent intro) into its acknowledgement. Because the runtime appends
        ``allowed_next_question`` right after, fusing the raw ack speaks the
        question TWICE - exactly the "repeating questions" the participant sees
        ("...your ZIP code? ...your ZIP code?"). So we drop any sentence that
        overlaps the next prompt, then any remaining question sentence, leaving
        only the human reaction. If nothing survives (the model gave ONLY the
        question), fall back to a short fresh bridge so the next prompt still
        lands warm instead of cold or doubled.

        This is ALSO the single place the verbatim-repeat guard runs. The model
        reuses the exact same bare ack ("Okay, cool." then "Okay, cool." then
        "Okay, cool.") turn after turn - the canned, robotic feel participants notice
        immediately. The catch: the model emits that ack with the whole next
        question glued on ("Okay, cool. What is the ZIP code?"), so the bare-ack
        check can only see it AFTER we strip the question off here. Running the
        dedup on the FINAL short lead-in (and tracking the last short ack) is the
        only thing that actually catches the repeat."""
        lead = self._strip_language_continue((ack or "").strip())
        if not lead:
            lead = self._fresh_bridge_ack(language)
        nxt = (allowed_next_question or "").strip()
        if nxt:
            parts = re.split(r"(?<=[\.\!\?])\s+", lead)
            kept = [
                s.strip()
                for s in parts
                if s.strip()
                and not _contains_verbatim_question(s, nxt)
                and not _contains_verbatim_question(nxt, s)
                # Also drop sentences that PARAPHRASE the upcoming prompt (the
                # model restating the consent intro / next question in its own
                # words). Without this the participant sees the same content twice
                # ("...automated survey... <pause> ...automated survey...").
                and not _sentence_overlaps_prompt(s, nxt)
            ]
            lead = " ".join(kept).strip()
        # Drop any leftover question the model tacked on (it may have rephrased
        # the next prompt so it didn't match the verbatim overlap above); the
        # runtime owns the question, so the lead-in must never carry one.
        lead = self._strip_question_sentences(lead)
        # Stripping the question can leave a dangling bridge word ("...gotcha.
        # So") that would glue onto the appended prompt ("So Before today...").
        # Remove it so the next prompt lands cleanly.
        lead = _strip_dangling_connective(lead)
        lead = _dedupe_repeated_ack_sentence(lead)
        lead = re.sub(r"\s+", " ", lead).strip(" ,;")
        if not lead:
            lead = self._fresh_bridge_ack(language)
        # Verbatim-repeat guard on the final, reply short ack.
        canon = self._canon_ack(lead)
        if (
            canon
            and self._looks_like_bare_ack(lead)
            and canon == getattr(self, "_last_move_forward_ack_canon", "")
        ):
            varied = self._fresh_bridge_ack(language, avoid_canon=canon)
            if varied:
                lead = varied
                canon = self._canon_ack(lead)
        self._last_move_forward_ack_canon = canon
        lead = self._dedup_leading_filler(lead, language)
        return lead

    def _natural_pick(self, en_options: list[str], es_options: Optional[list[str]] = None) -> str:
        """Pick a random natural variant for a DETERMINISTIC fallback line
        (dead-air, hold timeout, abuse end, technical recovery) that fires
        when no live LLM turn is possible. These can't be model-generated
        because there is no participant utterance to react to (or the LLM itself
        failed), but they must NOT be one canned robotic sentence either, so
        we vary the wording the way a person would."""
        if self.language == "es" and es_options:
            return random.choice(es_options)
        return random.choice(en_options)

    def _llm_time_left(self) -> float:
        """Seconds remaining in this turn's shared LLM budget (inf if unset)."""
        deadline = getattr(self, "_turn_llm_deadline", 0.0)
        if deadline <= 0.0:
            return float("inf")
        return deadline - time.monotonic()

    def _llm_budget_exhausted(self, need_seconds: float = 2.0) -> bool:
        """True when too little of the per-turn LLM budget remains to safely
        fire an OPTIONAL follow-on request. Such requests (tool-invocation repair, inline
        answer) are then skipped so the turn finishes on fast deterministic
        wording instead of stacking into long dead air on a slow model."""
        return self._llm_time_left() < need_seconds

    def _vary_move_forward_ack(self, text: str, language: Optional[str]) -> str:
        """Speak the model's OWN acknowledgement, verbatim. We no longer rotate
        in a curated pool of stock acks: a fixed pool of "Okay."/"Right."/
        "Lovely, thanks." phrases only flattened the model's natural, in-the-
        moment reactions into something canned, and swapping the model's wording
        for a random list entry is exactly the deterministic, robotic feel we are
        trying to remove. The system prompt now owns ack quality: it instructs
        the model to acknowledge the way a human naturally would - short, calm,
        fitted to what the participant actually said, and varied turn to turn. So this
        is just a passthrough; the only thing we still strip is the known-bad
        "I'll continue in English/Spanish" clause the model sometimes tacks on
        (always wrong mid-session - language is locked once at the start), which is
        a targeted scrub of a specific broken phrase, not an ack substitution.

        The ONE thing we still correct is verbatim repetition: the model
        sometimes reuses the exact same short ack two turns in a row ("Okay,
        cool." then "Okay, cool."), which is the canned, robotic feel participants
        notice immediately. When (and ONLY when) the ack is a short bare ack AND
        canonically identical to the one we used last turn, we swap in a fresh
        natural forward-bridge variant. A non-repeated or content-bearing ack
        passes through untouched, so the model's own wording is preserved."""
        cleaned = self._strip_language_continue((text or "").strip())
        canon = self._canon_ack(cleaned)
        if (
            canon
            and self._looks_like_bare_ack(cleaned)
            and canon == getattr(self, "_last_move_forward_ack_canon", "")
        ):
            varied = self._fresh_bridge_ack(language, avoid_canon=canon)
            if varied:
                cleaned = varied
        self._last_move_forward_ack_canon = self._canon_ack(cleaned)
        cleaned = self._dedup_leading_filler(cleaned, language)
        return cleaned

    @staticmethod
    def _canon_ack(text: str) -> str:
        """Lower-case alphanumeric canonicalisation for comparing two short
        acknowledgements turn-to-turn (so 'Okay, cool.' == 'okay cool')."""
        return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()

    def _fresh_bridge_ack(self, language: Optional[str], avoid_canon: str = "") -> str:
        """A short, varied, forward-leaning acknowledgement used ONLY to break a
        verbatim repeat of the previous turn's ack. These read as a natural
        bridge into the next question, never the banned stock corporate lines."""
        lang = (language or self.language or "en").strip().lower()
        en = [
            "oh nice",
            "got it",
            "right, makes sense",
            "mm okay",
            "yeah fair",
            "sounds good",
            "alright",
        ]
        es = [
            "vale",
            "claro",
            "muy bien",
            "perfecto",
            "bien",
            "ajá",
        ]
        pool = es if (lang == "es" and es) else en
        choices = [p for p in pool if self._canon_ack(p) != avoid_canon] or pool
        return random.choice(choices)

    # Leading interjections the model leans on to open an acknowledgement.
    # Qwen overwhelmingly defaults to "Ah," every turn, which reads robotic
    # even when the rest of the ack differs ("Ah, great." / "Ah, got it.").
    # The whole-phrase repeat guard never catches that, so we rotate the
    # OPENING filler whenever it repeats the one we used last turn.
    _ACK_LEAD_FILLERS_EN = [
        "Oh", "Okay", "Mm", "Right", "Yeah", "Gotcha", "I see", "Alright",
    ]
    _ACK_LEAD_FILLERS_ES = [
        "Mmm", "Vale", "Claro", "Bueno", "Ya veo",
    ]

    def _dedup_leading_filler(self, lead: str, language: Optional[str]) -> str:
        """Vary the OPENING interjection of an acknowledgement so the bot does
        not lean on the same filler turn after turn. We only touch the leading
        word; the rest of the model's reaction is preserved.

        Two things are enforced:
          1. "Ah," is the tic the model massively over-uses (it reads as robotic
             very fast), so it is ALWAYS swapped out for something else.
          2. We remember the last few openers we actually used and avoid
             repeating any of them, so the participant does not see the same
             interjection come back around every couple of turns."""
        text = (lead or "").strip()
        if not text:
            return lead
        lang = (language or self.language or "en").strip().lower()
        pool = (
            self._ACK_LEAD_FILLERS_ES
            if (lang == "es" and self._ACK_LEAD_FILLERS_ES)
            else self._ACK_LEAD_FILLERS_EN
        )
        canon_pool = {self._canon_ack(p) for p in pool}
        # Match a leading interjection that is immediately followed by a comma
        # or sentence break (i.e. a real opener, not a content word).
        m = re.match(r"^([A-Za-zÀ-ÿ]+(?:\s+[A-Za-zÀ-ÿ]+)?)\s*,", text)
        if not m:
            return lead
        opener = m.group(1)
        canon_opener = self._canon_ack(opener)
        # "Ah" is no longer in the pool; force it out wherever the model emits it.
        force_replace = canon_opener == "ah"
        if canon_opener not in canon_pool and not force_replace:
            # Not one of our recognised fillers - leave the model's wording.
            return lead
        recent = list(getattr(self, "_recent_ack_lead_fillers", []))
        if not force_replace and canon_opener not in recent:
            # Acceptable, fresh opener - keep it, just remember it.
            self._recent_ack_lead_fillers = (recent + [canon_opener])[-3:]
            return lead
        # "Ah", or a repeat of one we used recently - swap for something unused.
        avoid = set(recent) | {canon_opener}
        choices = [p for p in pool if self._canon_ack(p) not in avoid]
        if not choices:
            choices = [p for p in pool if self._canon_ack(p) != canon_opener] or pool
        replacement = random.choice(choices)
        self._recent_ack_lead_fillers = (
            recent + [self._canon_ack(replacement)]
        )[-3:]
        return replacement + text[m.end(1):]

    @staticmethod
    def _bot_text_includes_question(text: str) -> bool:
        """True when the assistant's own reply already asks something (text chat).

        Strict punctuation only — bot text is typed, not input parser, so '?' is reliable."""
        t = (text or "").strip()
        return bool(t) and ("?" in t or "\u00bf" in t)

    @staticmethod
    def _text_has_question(text: str) -> bool:
        """Detect that the participant asked something. Punctuation-first ('?' /
        inverted '¿'), which the recognizer usually emits. But the input layer often
        DROPS the '?' on a final (e.g. partial 'what is this district ?' ->
        final 'what is this district'), which would hide the question from
        the inline-answer safeguard, so we fall back to a small interrogative
        cue set (EN wh-words + ES accented forms; see _QUESTION_CUE_RE)."""
        t = (text or "").strip()
        if not t:
            return False
        if "?" in t or "\u00bf" in t:
            return True
        return bool(_QUESTION_CUE_RE.search(t)) or bool(_QUESTION_LEADIN_RE.search(t))

    @staticmethod
    def _is_direct_question_utterance(text: str) -> bool:
        """High-precision question check for open-text answer validation.

        Unlike ``_text_has_question``, this does not treat an embedded phrase
        such as "based on what you said" as a question.
        """
        t = (text or "").strip()
        if not t:
            return False
        if "?" in t or "¿" in t:
            return True
        return bool(
            re.match(
                r"^(?:i\s+mean\s*[,;-]?\s*)?(?:what|what'?s|why|how|who|"
                r"where|when|which|can\s+you|could\s+you|would\s+you|"
                r"do\s+you|does\s+it|is\s+it|are\s+you)\b",
                t,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _reply_already_asks_language(reply: str) -> bool:
        """True when the LLM's own reply already poses the English/Spanish
        choice (in either language). Used so the runtime does not append a
        SECOND copy of the language question right after the LLM's, which
        sounds like the bot is stuck repeating itself.

        We deliberately do NOT require a trailing '?' here: on the language slot
        the model sometimes phrases the choice as a statement ("...if you'd
        prefer English or Spanish for the survey.") with no '?', and requiring
        one let the runtime append a duplicate language question. Mentioning
        BOTH language names on this slot is signal enough that it already
        brought the participant back to the choice."""
        t = (reply or "").lower()
        asks_en = "english" in t and "spanish" in t
        asks_es = ("ingl\u00e9s" in t or "ingles" in t) and (
            "espa\u00f1ol" in t or "espanol" in t
        )
        return asks_en or asks_es

    @staticmethod
    def _reply_already_asks_consent(reply: str) -> bool:
        """True when the LLM's reply already asks the participate/consent
        question, so the runtime should not tack on its own copy."""
        t = (reply or "").lower()
        if "?" not in t and "\u00bf" not in t:
            return False
        return "participate" in t or "participar" in t or "continue" in t or "seguimos" in t or "cool if" in t

    @staticmethod
    def _extract_reply_from_json(raw: str) -> str:
        """Pull a usable reply sentence out of a fill_slot JSON blob the model
        emitted when we wanted plain prose. Returns '' if nothing speakable is
        found. Best-effort: tolerant of leading/trailing junk around the JSON."""
        text = (raw or "").strip()
        # Isolate the outermost {...} so stray prose around it does not break
        # the parse.
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start : end + 1] if (start != -1 and end > start) else text
        for blob in (candidate, text):
            try:
                data = json.loads(blob)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(data, dict):
                args = data.get("arguments")
                if isinstance(args, dict) and args.get("reply_text"):
                    return str(args["reply_text"]).strip()
                if data.get("reply_text"):
                    return str(data["reply_text"]).strip()
            break
        return ""

    def _inline_answer_system_prompt(self, lang: str) -> str:
        """A SMALL, tool-free persona prompt used only to answer a participant's
        side-question. We deliberately do NOT reuse self.system_prompt here:
        that prompt defines the fill_slot tool, so the 4B kept replying with
        JSON or dodging into a self-introduction instead of just answering.
        With no tool in sight and only the persona facts, it reliably returns
        one plain conversational sentence."""
        name = (
            self.persona.get("name")
            or self.persona.get("name_female")
            or self.persona.get("name_male")
            or "Ana"
        )
        org = (
            self.persona.get("organization")
            or self.persona.get("organization_short")
            or ("the District" if lang != "es" else "el Distrito")
        )
        if lang == "es":
            details = (
                self.persona.get("what_the_district_does_short_es")
                or self.persona.get("purpose_es")
                or ""
            ).strip()
            facts = f"Sobre {org}: {details}" if details else f"Organización: {org}."
            return (
                f"Eres {name}, asistente automatizado de encuesta por chat de {org}; no eres una persona. {facts}\n\n"
                "La persona hizo una pregunta o comentario. Responde en UNA frase breve "
                "y natural, como en un chat de texto. Si es cortesía social, responde "
                "con naturalidad. Si pregunta por la organización o la encuesta, usa "
                "solo los datos de arriba. NO hagas preguntas, NO repitas la pregunta "
                "de la encuesta, NO te presentes de nuevo. Devuelve solo la frase."
            )
        details = (
            self.persona.get("what_the_district_does_short_en")
            or self.persona.get("purpose")
            or self.persona.get("purpose_en")
            or ""
        ).strip()
        incentive = str(self.persona.get("incentive") or "").strip()
        selling = self.persona.get("is_selling_anything")
        fact_parts = [f"About {org}: {details}" if details else f"Organization: {org}."]
        if incentive:
            fact_parts.append(f"Incentive: {incentive}")
        if selling is not None:
            fact_parts.append(f"Selling anything: {'no' if selling is False else 'yes'}")
        facts = " ".join(fact_parts)
        return (
            f"You are {name}, a warm automated text-chat survey assistant for {org}, not a human. {facts}\n\n"
            "The participant asked a side question or made a comment. Reply in ONE "
            "short chat sentence — polished, natural, and professional. If it's small "
            "talk, reciprocate briefly. If it's about the organization or survey, "
            "use only the facts above. Do NOT ask a question, repeat the survey "
            "question, or re-introduce yourself. Reply with just the sentence."
        )

    async def _compose_inline_answer(self, user_text: str) -> str:
        """The participant asked an in-scope question (or social small talk) while
        ALSO giving a usable slot answer, but the model only returned a bare
        acknowledgement - so their question would be dropped. Make one tight,
        focused request with a SMALL tool-free persona prompt to answer JUST their
        question in a single short sentence. The participant then leads with this
        answer and we still advance the slot in the same turn (no extra
        back-and-forth). Returns '' on any failure so the participant falls back to
        the plain acknowledgement."""
        q = (user_text or "").strip()
        if not q:
            return ""
        lang = (self.language or "en").strip().lower()
        system_prompt = self._inline_answer_system_prompt(lang)
        if self._llm_budget_exhausted(2.0):
            logger.info(
                "[agent] skipping inline-answer compose - per-turn LLM budget "
                "spent session_id=%s",
                self.state.session_id,
            )
            return ""
        try:
            result = await asyncio.wait_for(
                self.llm.chat_blocking(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": q},
                    ],
                    max_tokens=80,
                    temperature=0.3,
                    disable_thinking=True,
                ),
                timeout=max(1.0, self._llm_time_left()),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[agent] inline-answer compose failed session_id=%s error=%s",
                self.state.session_id,
                exc,
            )
            return ""
        raw = self._strip_think((result or {}).get("text") or "").strip()
        # The dedicated prompt above has no tool, so prose is expected. This
        # JSON salvage is just a belt-and-suspenders safety net in case the
        # model still slips into a fill_slot blob - lift out reply_text
        # rather than dropping the participant's question on the floor.
        if not raw:
            return ""
        if raw[:1] in "{[" or "fill_slot" in raw or '"action"' in raw:
            salvaged = self._extract_reply_from_json(raw)
            if not salvaged:
                return ""
            raw = salvaged
        # raw is already free of tool-invocation/JSON shapes (rejected above), so a
        # minimal in-scope scrub is enough here. (The full _sanitize_stage2_text
        # is a closure defined inside handle_user and not visible from here.)
        answer = self._strip_help_desk_offers(raw).strip().strip('"').strip()
        # The model often appends a trailing question to an otherwise useful
        # answer ("...hosts community events. Is there anything else you'd
        # like to know?"). Discarding the WHOLE answer for that dropped the
        # participant's question entirely ("tell me about the district" got only
        # "Alright."). Instead, strip just the question sentence(s) and keep
        # the informative part. Only give up if nothing substantive remains
        # (e.g. the model merely echoed the survey question back).
        answer = self._strip_question_sentences(answer)
        if not answer:
            return ""
        return self._trim_to_brief(answer)

    def _known_fact_answer_for_question(self, user_text: str) -> str:
        """Answer common survey questions when the LLM has already timed out.

        This is only a failure-path lookup over configured persona facts. It
        prevents a mixed answer such as "yes, what's it about?" from degrading
        into a vague acknowledgement after the model returned no decision.
        """
        text = re.sub(r"\s+", " ", (user_text or "").lower()).strip()
        if not text or not self._text_has_question(user_text):
            return ""

        lang = (self.language or "en").lower()
        name = str(self.persona.get("name") or "Sam").strip()
        org = str(
            self.persona.get("organization")
            or self.persona.get("organization_short")
            or "the District"
        ).strip()

        if re.search(r"\b(who (are|is)|who'?s this|your name|quien eres|quién eres)\b", text):
            return (
                f"Soy {name}, de {org}."
                if lang.startswith("es")
                else f"I'm {name}, with {org}."
            )

        about_survey = bool(
            re.search(
                r"\b(what'?s? (it|this|the survey) about|what is (it|this) about|"
                r"what(?:'s|s| is) this(?: survey)?$|"
                r"why (the |this )?survey|purpose|de que (se trata|trata)|"
                r"de qué (se trata|trata)|para que es|para qué es)\b",
                text,
            )
        )
        if about_survey:
            purpose = str(
                self.persona.get("purpose_es" if lang.startswith("es") else "purpose")
                or self.persona.get("purpose")
                or ""
            ).strip()
            if purpose:
                return (
                    f"Es para {purpose}."
                    if lang.startswith("es")
                    else f"It's to {purpose}."
                )

        about_district = bool(
            re.search(
                r"\b(what(?:'s|s| is) (that|it|the district)|"
                r"what does (it|the district) do|"
                r"does (it|the district) (?:like )?(help|assist|support)|"
                r"do y(?:ou|['’]?all) (?:like )?(help|assist|support)|"
                r"tell me (more )?about (it|the district))\b",
                text,
            )
        )
        if about_district:
            details = str(
                self.persona.get(
                    "what_the_district_does_short_es"
                    if lang.startswith("es")
                    else "what_the_district_does_short_en"
                )
                or self.persona.get("purpose_es" if lang.startswith("es") else "purpose")
                or ""
            ).strip()
            if details:
                return details

        if re.search(r"\b(get anything|paid|payment|incentive|gift card|reward|premio|pago)\b", text):
            incentive = str(
                self.persona.get("incentive_es" if lang.startswith("es") else "incentive")
                or self.persona.get("incentive")
                or ""
            ).strip()
            if incentive:
                return incentive

        if re.search(r"\b(anonymous|privacy|private|anonim|privacidad)\b", text):
            anonymous = self.persona.get("responses_are_anonymous")
            if anonymous is True:
                return (
                    "Sí, tus respuestas son anónimas."
                    if lang.startswith("es")
                    else "Yes, your answers are anonymous."
                )

        if self.state.current_slot == "q2_zip" and re.search(
            r"\b(?:why|what for|how come)\b.*\b(?:zip|code|want|need|ask|that|it)\b|"
            r"\b(?:why|what for|how come)\s+(?:do|would|are)\s+you\b",
            text,
        ):
            return (
                "Usamos el código postal para confirmar que estamos llegando a miembros de la comunidad; no identifica tu domicilio."
                if lang.startswith("es")
                else "We use the ZIP code to confirm we're reaching community members; it doesn't identify your home address."
            )

        if self.state.current_slot in {"q7_dollars_aware", "q7_dollars_unaware"} and re.search(
            r"\b(?:more\s+info(?:rmation)?|explain|tell\s+me|how|what)\b.*"
            r"\b(?:money|funds?|funding|public\s+dollars?|budget|spend|use)\b|"
            r"\b(?:money|funds?|funding|public\s+dollars?|budget)\b.*"
            r"\b(?:used|spent|allocated|work)\b",
            text,
        ):
            details = str(
                self.persona.get(
                    "what_the_district_does_short_es"
                    if lang.startswith("es")
                    else "what_the_district_does_short_en"
                )
                or ""
            ).strip()
            if lang.startswith("es"):
                return (
                    f"La información que tengo es general: {details} "
                    "No tengo un desglose detallado de cómo se asignan los fondos públicos."
                ).strip()
            return (
                f"The information I have is general: {details} "
                "I don't have a detailed breakdown of how public dollars are allocated."
            ).strip()

        return ""

    def _substantive_side_answer_from_reply(
        self, reply_text: str, user_text: str
    ) -> str:
        """Keep a useful side-question answer already written by the main LLM.

        Gate transitions used to discard the main decision's good reply_text
        and ask the LLM a second time. That could replace a correct purpose
        answer with a content-free acknowledgement. Strip only trailing
        questions, then verify the remaining sentence carries actual content.
        """
        candidate = self._strip_question_sentences((reply_text or "").strip())
        candidate = self._trim_to_brief(candidate)
        if not candidate or self._looks_like_bare_ack(candidate):
            return ""

        words = re.findall(r"[a-záéíóúñü']+", candidate.lower())
        if len(words) < 3:
            return ""

        known_answer = self._known_fact_answer_for_question(user_text)
        if not known_answer:
            return candidate if len(words) >= 5 else ""

        stop_words = {
            "about", "after", "and", "are", "for", "from", "into", "is",
            "it", "its", "our", "the", "this", "to", "your", "you", "de",
            "del", "el", "es", "la", "las", "los", "para", "por", "que",
            "se", "su", "tus", "y",
        }
        expected = {
            word
            for word in re.findall(r"[a-záéíóúñü']+", known_answer.lower())
            if len(word) >= 4 and word not in stop_words
        }
        actual = {word for word in words if len(word) >= 4 and word not in stop_words}
        return candidate if len(expected & actual) >= 2 else ""

    def _brief_reask_for_slot(
        self,
        active_slot: Optional[str],
        active_question: str,
    ) -> str:
        """Build a short, natural reask for the active slot. We drop
        any opener/preamble that may appear at the start of the
        configured question text and keep only the FINAL question
        sentence so the participant sees a tight prompt, e.g.::

            "To continue, would you prefer to continue in English or Spanish?"

        instead of replaying the full "Hi, this is Ana ..." opener
        again.
        """
        question = (active_question or "").strip() or self._slot_question_text_for(active_slot, self.language)
        if not question:
            return ""
        short_question = _last_question_sentence(question) or question
        # This is the LAST-RESORT silence guard (the LLM is supposed to compose
        # its own natural transition; see RETURNING TO A QUESTION in the prompt).
        # When it fires, vary the little bridge - and often use none at all - so
        # even the fallback never sounds like a fixed "To continue, ..." stamp
        # every time.
        if self.language == "es":
            bridges = ["", "", "Entonces, ", "Bueno, ", "Y, "]
        else:
            bridges = ["", "", "So, ", "Okay, ", "Alright, "]
        bridge = random.choice(bridges)
        # Lower-case the question's first letter when a bridge precedes it so
        # "So, Would you..." reads as "So, would you...". Skip acronyms (second
        # letter also uppercase, e.g. "ZIP") and skip when there is no bridge.
        if (
            bridge
            and short_question[:1].isupper()
            and not short_question[1:2].isupper()
        ):
            short_question = short_question[:1].lower() + short_question[1:]
        return f"{bridge}{short_question}".strip()

    def _continue_confirm_line(self) -> str:
        """Short, varied 'does that clear it up - okay to keep going?'
        confirmation reply AFTER we answer a participant's in-scope question,
        INSTEAD of immediately re-asking the survey question. The LLM normally
        composes its own (see HANDLING A PARTICIPANT'S QUESTION in the prompt); this is the
        deterministic silence-guard fallback when it forgot to. Kept warm and
        varied so it never sounds canned. It must NOT contain the survey
        question - it only checks whether the participant is ready to move on."""
        return self._natural_pick(
            [
                "does that help? cool to keep going?",
                "make sense? want to continue?",
                "that answer it? good to keep going?",
                "got it — shall we keep going?",
            ],
            [
                "¿eso ayuda? ¿seguimos?",
                "¿tiene sentido? ¿continuamos?",
                "¿respondí? ¿seguimos?",
                "¿listo para seguir?",
            ],
        )

    def _clarify_reask_for_slot(
        self,
        active_slot: Optional[str],
        active_question: str,
        partial_value: Optional[str] = None,
    ) -> str:
        """Like _brief_reask_for_slot, but framed as a CLARIFICATION: it opens
        by signalling we didn't catch the participant, then re-asks. We use this on
        runtime fallback paths that fire precisely because we couldn't use what
        the participant wrote (suppressed repeat, rejected apply) - so the participant
        sees "sorry, I didn't get that, what's your ZIP?" instead of the
        bare question restated, which sounds like we ignored them.

        If ``partial_value`` is given, reflect it back the way a person would:
        "Sorry, I only got <that>, ..." instead of a blanket "didn't get that".
        """
        reask = self._brief_reask_for_slot(active_slot, active_question)
        if not reask:
            return ""
        reflected = (partial_value or "").strip()
        # Only reflect a short, clean token (a partial / cut-off answer of any
        # kind). A long phrase reads oddly quoted back and likely isn't a clean
        # misread of a single value.
        if reflected and len(reflected) <= 20 and "?" not in reflected:
            lead = self._natural_pick(
                [
                    f"Sorry, I only saw {reflected}.",
                    f"Hmm, I just got {reflected}.",
                    f"Sorry, all I got was {reflected}.",
                ],
                [
                    f"Perdón, solo vi {reflected}.",
                    f"Mmm, solo recibí {reflected}.",
                    f"Perdón, solo llegó {reflected}.",
                ],
            )
            return f"{lead} {reask}".strip()
        lead = self._natural_pick(
            [
                "Sorry, I'm not sure I got that.",
                "Sorry, I didn't quite understand that.",
                "Hmm, could you clarify?",
                "I might have missed that — can you rephrase?",
            ],
            [
                "Perdón, no entendí bien.",
                "Perdón, ¿puede aclarar?",
                "No estoy segura de haber entendido.",
                "¿Puede repetirlo de otra forma?",
            ],
        )
        # Lower-case the reask's leading bridge-less capital so it reads as one
        # natural sentence after the lead ("Sorry, I didn't catch that. what's
        # your ZIP?" -> keep the question's own capitalization; just join).
        return f"{lead} {reask}".strip()

    def _compose_safe_recovery_for_action(
        self,
        *,
        action: str,
        pre_action_slot: Optional[str],
        pre_action_question: str,
    ) -> str:
        """Generic config/persona/slot-driven recovery used when the LLM
        emits an action that requires speech but the assistant turn
        produced no participant-facing text. Works for ALL slots, not only
        consent/language_pick.

        For an in-scope user question on language_pick, this acknowledges
        the survey purpose then asks the language choice. For consent,
        it briefly explains and then asks the configured consent prompt.
        For other slots, it explains the slot purpose briefly using slot
        instructions (if any) then re-asks the configured question.
        """
        org = (
            self.persona.get("organization")
            or self.persona.get("organization_short")
            or ("the District" if self.language == "en" else "el Distrito")
        )
        purpose_en = (
            self.persona.get("purpose")
            or self.persona.get("purpose_en")
            or "a short community survey"
        )
        purpose_es = (
            self.persona.get("purpose_es")
            or "una breve encuesta comunitaria"
        )
        details_en = (
            self.persona.get("what_the_district_does_short_en") or ""
        ).strip()
        details_es = (
            self.persona.get("what_the_district_does_short_es") or ""
        ).strip()

        active_slot = pre_action_slot or self.state.current_slot
        lang = self.language or "en"

        if active_slot == "language_pick":
            lang_prompt = (
                pre_action_question
                or self._language_pick_prompt(lang)
            )
            # Deliberately keep this short. The earlier multi-sentence
            # version ("I'm texting on behalf of {org} for {purpose}.
            # {details_en} {lang_prompt}") generated ~480-char essays
            # that took 25-30s on text output and felt scripted to the participant,
            # especially when fired as a recovery right after the bot
            # had already started writing. A single short ask returns
            # the floor cleanly.
            if lang == "es":
                return lang_prompt
            return lang_prompt

        if active_slot == "consent":
            consent_q = self._consent_question(lang)
            if lang == "es":
                expl = (
                    f"Sí, es una breve encuesta de {org} sobre {purpose_es}. "
                    "Las respuestas son anónimas."
                )
            else:
                expl = (
                    f"Yes — it's a short survey for {org} about {purpose_en}. "
                    "Responses are anonymous."
                )
            return f"{expl} {consent_q}".strip()

        # Generic slot: use slot instructions if any, then re-ask configured question.
        slot = self._slot_definition(active_slot) if active_slot else None
        question = (
            pre_action_question
            or self._slot_question_text_for(active_slot, lang)
        )
        instruction = ""
        if slot:
            instruction = (
                slot.get(f"instruction_text_{lang}")
                or slot.get("instruction_text_en")
                or ""
            ).strip()
        if action in {"clarify", "repeat_question"} and question:
            if lang == "es":
                lead = "Perdón, déjeme preguntar eso otra vez:"
            else:
                lead = "Sorry, let me ask that again:"
            body = f"{instruction} {question}".strip() if instruction else question
            return f"{lead} {body}".strip()
        if action in {"answer_user_question", "acknowledge_off_topic", "redirect_off_topic"} and question:
            if lang == "es":
                head = f"Es una encuesta breve de {org} sobre {purpose_es}."
            else:
                head = f"It's a short survey for {org} about {purpose_en}."
            body = f"{instruction} {question}".strip() if instruction else question
            return f"{head} {body}".strip()
        if question:
            return question
        return ""

    def _active_stage1_context(self, turn_decision: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        td = turn_decision or {}
        maybe = td.get("stage1_context")
        if isinstance(maybe, dict):
            return dict(maybe)
        return self.get_stage1_resolution_context()

    def _get_active_question_for_recovery(self, turn_decision: Optional[dict[str, Any]] = None) -> str:
        _ = turn_decision
        return self._current_slot_question_text()

    def _get_active_slot_for_recovery(self, turn_decision: Optional[dict[str, Any]] = None) -> Optional[str]:
        _ = turn_decision
        return self.state.current_slot

    def _peek_next_flow_slot_after(self, slot_id: str) -> Optional[str]:
        if slot_id == "language_pick":
            return "consent"
        if slot_id == "consent":
            return self._peek_first_askable_slot()
        return self._peek_next_askable_slot_after(slot_id)

    def _peek_first_askable_slot(self) -> Optional[str]:
        for slot in self.state.config.get("survey_slots", []):
            sid = slot.get("id")
            if not sid or self.state.slots.get(sid) is not None:
                continue
            if not _slot_is_askable(slot, self.state):
                continue
            return sid
        return None

    def _peek_next_askable_slot_after(self, slot_id: str) -> Optional[str]:
        seen = False
        for slot in self.state.config.get("survey_slots", []):
            sid = slot.get("id")
            if not sid:
                continue
            if sid == slot_id:
                seen = True
                continue
            if not seen:
                continue
            if self.state.slots.get(sid) is not None:
                continue
            if not _slot_is_askable(slot, self.state):
                continue
            return sid
        return None

    def _predict_next_after_slot_fill(self, slot_id: str, value: Any) -> tuple[Optional[str], Optional[str]]:
        slot = _slot_by_id(self.state.config, slot_id)
        if slot is None:
            return (None, None)
        temp = replace(
            self.state,
            slots=dict(self.state.slots),
            branch_facts=dict(self.state.branch_facts),
        )
        temp.slots[slot_id] = value
        screen_check = _screen_out_check(self.state.config, slot_id, value, temp)
        if screen_check is not None:
            return (None, None)
        slots = self.state.config.get("survey_slots", [])
        if slot_id in {"language_pick", "consent"}:
            remaining_slots = slots
        else:
            current_index = next(
                (
                    index
                    for index, configured_slot in enumerate(slots)
                    if configured_slot.get("id") == slot_id
                ),
                -1,
            )
            remaining_slots = slots[current_index + 1 :]
        for s in remaining_slots:
            sid = s.get("id")
            if not sid:
                continue
            if temp.slots.get(sid) is not None:
                continue
            if not _slot_is_askable(s, temp):
                continue
            question = (
                s.get(f"question_text_{self.language}")
                or s.get("question_text_en")
                or ""
            ).strip() or None
            return (sid, question)
        return (None, None)

    def _was_slot_question_sent(self, slot_id: Optional[str]) -> bool:
        if not slot_id:
            return False
        if slot_id == "language_pick":
            return True
        q = self._slot_question_text_for(slot_id, self.language)
        if not q:
            return False
        for turn in reversed(self.state.recent_turns(24)):
            if turn.get("role") != "assistant":
                continue
            if _contains_verbatim_question(turn.get("content", ""), q):
                return True
        return False

    def _required_gate_failure_for_slot(self, slot_id: str) -> Optional[str]:
        """Required-gate guards: only state-transition prerequisites
        (language picked, consent yes, q1_age yes, q2_zip filled,
        q2a_boundary yes when applicable).

        The verbatim "prompt-was-reply-this-turn" checks were removed
        because they rejected perfectly valid participant answers when the
        agent paraphrased the configured question. The agent's system
        prompt enforces verbatim question wording as a soft invariant;
        a paraphrase is now a quality-of-prompt issue, not a state
        machine rejection.
        """
        if slot_id == "language_pick":
            return None
        if not self.state.language_switch_used:
            return "language_not_selected"
        if slot_id == "consent":
            return None
        if self.state.consent != "yes":
            return "consent_not_yes"
        if slot_id == "q1_age":
            return None
        if self.state.slots.get("q1_age") != "yes":
            return "q1_age_not_yes"
        if slot_id == "q2_zip":
            return None
        if self.state.slots.get("q2_zip") is None:
            return "q2_zip_missing"
        if self.state.branch_facts.get("q2_zip_needs_boundary") is True:
            if slot_id == "q2a_boundary":
                return None
            if self.state.slots.get("q2a_boundary") != "yes":
                return "q2a_boundary_not_passed"
        return None

    def _validate_slot_answer_runtime(
        self,
        *,
        slot_id: str,
        value: Any,
        source: str,
        user_text: str,
        resolution: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Validate and coerce an LLM-proposed slot value.

        The single-stage agent emits values in the configured shape via
        the fill_slot tool, so this function is now a thin normalizer with a
        deterministic grounding guard for destructive consent values:
            - language_pick: accept "en" / "es" (also "english" /
              "spanish" / "espanol" / "español" as a tolerance for the
              model occasionally emitting the word instead of the code)
            - consent: derive "yes" / "no" from the participant's own text;
              never trust a contradictory model value
            - other slots: defer to _coerce_slot_value which enforces
              allowed_values from survey_config.json
        Other configured slots do not use raw-text phrase matching here.
        """
        out: dict[str, Any] = {
            "valid": False,
            "reason": "",
            "value": None,
            "next_slot": None,
            "next_question": None,
            "screen_out_status": None,
        }

        def _norm_language(raw: Any) -> Optional[str]:
            candidate = _normalise_value(raw)
            if candidate in {"en", "english"}:
                return "en"
            if candidate in {"es", "spanish", "espanol", "español"}:
                return "es"
            return None

        gate_fail = self._required_gate_failure_for_slot(slot_id)
        if gate_fail:
            out["reason"] = gate_fail
            return out
        # Advisory: log when the configured question for this slot has
        # not yet been reply verbatim. This used to be a hard reject
        # ("question_not_shown") which prevented the LLM from
        # paraphrasing the question even when the participant's answer was
        # otherwise valid; the soft constraint lives in the system
        # prompt now.
        if slot_id != "language_pick" and not self._was_slot_question_sent(slot_id):
            logger.info(
                "[state_guard_advisory] session_id=%s slot=%r reason=question_not_reply_verbatim "
                "source=%s value=%r",
                self.state.session_id,
                slot_id,
                source,
                value,
            )

        if slot_id == "language_pick":
            normalized_lang = _norm_language(value)
            if not candidate_is_supported_by_user_text(
                normalized_lang,
                user_text,
                "language_choice",
                "language_pick",
            ):
                out["reason"] = "language_value_not_supported_by_user_text"
                return out
            if normalized_lang == "en":
                out.update(
                    {
                        "valid": True,
                        "value": "en",
                        "next_slot": "consent",
                        "next_question": self._consent_prompt("en"),
                    }
                )
                return out
            if normalized_lang == "es":
                out.update(
                    {
                        "valid": True,
                        "value": "es",
                        "next_slot": "consent",
                        "next_question": self._consent_prompt("es"),
                    }
                )
                return out
            out["reason"] = "invalid_language_value"
            return out

        if slot_id == "consent":
            consent_answer = _detect_consent_answer(str(value or ""))
            grounded_answers = [
                answer
                for answer in ("yes", "no")
                if candidate_is_supported_by_user_text(
                    answer,
                    user_text,
                    "yes_no",
                    "consent",
                )
            ]
            if len(grounded_answers) != 1:
                out["reason"] = "consent_value_not_supported_by_user_text"
                return out
            grounded_answer = grounded_answers[0]
            if consent_answer != grounded_answer:
                logger.warning(
                    "[state_guard] corrected ungrounded consent value "
                    "session_id=%s source=%s model_value=%r grounded_value=%r "
                    "user_text=%r",
                    self.state.session_id,
                    source,
                    consent_answer,
                    grounded_answer,
                    user_text,
                )
            consent_answer = grounded_answer
            out["valid"] = True
            out["value"] = consent_answer
            if consent_answer == "yes":
                next_slot = self._peek_first_askable_slot()
                out["next_slot"] = next_slot
                out["next_question"] = self._slot_question_text_for(next_slot, self.language)
            return out

        slot = self._slot_definition(slot_id)
        if slot is None:
            out["reason"] = "unknown_slot"
            return out
        response_type = str(slot.get("response_type") or "").strip()
        if not response_type:
            out["reason"] = "missing_response_type"
            return out

        if response_type == "open_text":
            # Open responses belong to the participant, not the model. Store
            # their actual words and reject a model-invented answer when the
            # participant was correcting or referring to an earlier turn.
            candidate_text = (user_text or "").strip()
            if not candidate_text:
                out["reason"] = "empty_open_text"
                return out
            if (
                self._is_navigation_or_meta_utterance(candidate_text)
                or (
                    self._is_direct_question_utterance(candidate_text)
                    and not self._is_open_hypothesis_answer(slot_id, candidate_text)
                )
            ):
                out["reason"] = "open_text_question_or_navigation"
                return out
            # Light safety screens: filler-only / abuse stay because
            # they're per-session invariants regardless of LLM output.
            # The Stage 1 classification cross-check is gone.
            if self.is_filler_only(candidate_text):
                out["reason"] = "open_text_filler_only"
                return out
            if self.contains_abuse(candidate_text):
                out["reason"] = "open_text_abuse"
                return out
            coerced = _coerce_slot_value(candidate_text, slot=slot, config=self.state.config)
        else:
            coerced = _coerce_slot_value(_normalise_value(value), slot=slot, config=self.state.config)
            grounded = self._derive_answer_candidate_from_text(slot, user_text)
            if response_type in {"scale_sentiment", "scale_confidence"} and grounded is None:
                out["reason"] = "scale_value_not_supported_by_user_text"
                return out
            if grounded is not None and grounded != coerced:
                logger.warning(
                    "[state_guard] corrected ungrounded slot value "
                    "session_id=%s source=%s slot=%r model_value=%r "
                    "grounded_value=%r user_text=%r",
                    self.state.session_id,
                    source,
                    slot_id,
                    coerced,
                    grounded,
                    user_text,
                )
                coerced = grounded

        if coerced is None:
            out["reason"] = "invalid_slot_value"
            return out
        if slot_id == "q3_familiar_with_district" and coerced == "not_sure":
            coerced = "no"

        temp = replace(
            self.state,
            slots=dict(self.state.slots),
            branch_facts=dict(self.state.branch_facts),
        )
        temp.slots[slot_id] = coerced
        screen_out_status = _screen_out_check(self.state.config, slot_id, coerced, temp)
        next_slot, next_question = self._predict_next_after_slot_fill(slot_id, coerced)

        out.update(
            {
                "valid": True,
                "reason": "ok",
                "value": coerced,
                "screen_out_status": screen_out_status,
                "next_slot": next_slot,
                "next_question": next_question,
            }
        )
        return out

    async def apply_slot_result(
        self,
        *,
        current_slot: Optional[str],
        value: Any,
        action: str,
        reply_text: str,
        source: str,
        stage1_resolution: Optional[dict[str, Any]] = None,
        stage2_tool_call: Optional[dict[str, Any]] = None,
        user_text: Optional[str] = None,
        turn_id: Optional[int] = None,
        llm_slot_id: Optional[str] = None,
        llm_next_slot_id: Optional[str] = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        sid = self.state.session_id
        active_slot = current_slot or self.state.current_slot
        if action != "answer":
            return {"applied": False, "reason": f"unsupported_action:{action}"}
        target_slot = llm_slot_id or active_slot
        if not target_slot:
            return {
                "applied": False,
                "reason": "missing_target_slot",
                "recovery_prompt": self._slot_question_text_for(active_slot, self.language),
            }
        if active_slot and target_slot != active_slot:
            # Open-ended slots accept ANY substantive utterance as the answer.
            # The model sometimes mis-tags an open answer with an EARLIER slot
            # id - e.g. the participant says "I'm not sure what it does" on an open
            # question and the model routes it to the prior yes/no/unsure slot
            # as value="not_sure". Rejecting that bounces the participant into a
            # robotic "sorry, I didn't catch that" loop even though they
            # answered perfectly fine. So when we are ON an open-ended slot,
            # re-target the answer to the CURRENT slot using the participant's own
            # words and let it through instead of looping.
            active_def = self._slot_definition(active_slot)
            active_rt = str((active_def or {}).get("response_type") or "").strip().lower()
            if "open" in active_rt and (user_text or "").strip():
                logger.info(
                    "[state_guard] retargeted wrong slot_id to current open slot "
                    "session_id=%s turn_id=%s current_slot=%r llm_slot_id=%r",
                    sid,
                    turn_id,
                    active_slot,
                    target_slot,
                )
                target_slot = active_slot
                value = (user_text or "").strip()
            else:
                logger.warning(
                    "[state_guard] rejected wrong slot_id session_id=%s turn_id=%s current_slot=%r llm_slot_id=%r action=%r",
                    sid,
                    turn_id,
                    active_slot,
                    target_slot,
                    action,
                )
                return {
                    "applied": False,
                    "reason": "wrong_slot_id",
                    "llm_slot_id": target_slot,
                    "current_slot": active_slot,
                    "recovery_prompt": self._slot_question_text_for(active_slot, self.language),
                }

        validation = self._validate_slot_answer_runtime(
            slot_id=target_slot,
            value=value,
            source=source,
            user_text=(user_text or ""),
            resolution=stage1_resolution,
        )
        logger.info(
            "[state_guard_validate] session_id=%s turn_id=%s source=%s slot=%r value=%r valid=%s reason=%s",
            sid,
            turn_id,
            source,
            target_slot,
            value,
            validation.get("valid"),
            validation.get("reason"),
        )
        if not validation.get("valid"):
            state_guard_ms = int((time.monotonic() - started) * 1000)
            logger.info(
                "[state_guard_timing] session_id=%s turn_id=%s source=%s duration_ms=%s valid=false reason=%s",
                sid,
                turn_id,
                source,
                state_guard_ms,
                validation.get("reason"),
            )
            logger.warning(
                "[turn_rejected] session_id=%s turn_id=%s slot=%r source=%s reason=%s recovery_prompt=%r",
                sid,
                turn_id,
                target_slot,
                source,
                validation.get("reason"),
                self._slot_question_text_for(target_slot, self.language),
            )
            return {
                "applied": False,
                "reason": validation.get("reason") or "validation_failed",
                "recovery_prompt": self._slot_question_text_for(target_slot, self.language),
                "duration_ms": state_guard_ms,
            }

        normalized = validation.get("value")
        previous_value = (
            self.state.consent
            if target_slot == "consent"
            else (self.state.language if target_slot == "language_pick" else self.state.slots.get(target_slot))
        )
        apply_started = time.monotonic()
        state_guard_ms = int((apply_started - started) * 1000)
        logger.info(
            "[state_guard_timing] session_id=%s turn_id=%s source=%s duration_ms=%s valid=true reason=%s",
            sid,
            turn_id,
            source,
            state_guard_ms,
            validation.get("reason"),
        )
        if target_slot == "language_pick":
            self.state.language = str(normalized)
            self.state.language_switch_used = True
            session_store.set_language(sid, str(normalized))
        elif target_slot == "consent":
            self.state.consent = str(normalized)
            session_store.set_consent(sid, str(normalized))
        else:
            self.state.slots[target_slot] = normalized
            session_store.update_field(sid, target_slot, normalized)
        apply_done = time.monotonic()
        slot_apply_ms = int((apply_done - apply_started) * 1000)
        logger.info(
            "[slot_apply_timing] session_id=%s turn_id=%s source=%s duration_ms=%s slot=%r result=applied",
            sid,
            turn_id,
            source,
            slot_apply_ms,
            target_slot,
        )
        logger.info(
            "[slot_apply] session_id=%s turn_id=%s source=%s slot=%r value=%r previous_value=%r result=applied",
            sid,
            turn_id,
            source,
            target_slot,
            normalized,
            previous_value,
        )

        screen_out_status = validation.get("screen_out_status")
        if screen_out_status:
            logger.info(
                "[screen_out] session_id=%s turn_id=%s slot=%r value=%r reason=%s reply_text=%r",
                sid,
                turn_id,
                target_slot,
                normalized,
                screen_out_status,
                (reply_text or "").strip()[:220],
            )
            await self.force_end(str(screen_out_status))
            return {
                "applied": True,
                "slot_id": target_slot,
                "value": normalized,
                "screen_out_status": screen_out_status,
                "state_guard_ms": state_guard_ms,
                "slot_apply_ms": slot_apply_ms,
                "next_slot": None,
                "next_question": None,
            }

        runtime_next_slot = validation.get("next_slot")
        runtime_next_question = validation.get("next_question")
        if llm_next_slot_id and llm_next_slot_id != runtime_next_slot:
            logger.warning(
                "[state_guard] ignored llm next_slot_id session_id=%s turn_id=%s current_slot=%r llm_next_slot=%r runtime_next_slot=%r",
                sid,
                turn_id,
                active_slot,
                llm_next_slot_id,
                runtime_next_slot,
            )
        if target_slot == "consent" and normalized == "no":
            await self.force_end("declined")
            runtime_next_slot = None
            runtime_next_question = None
        elif runtime_next_slot:
            self._set_current_slot(str(runtime_next_slot))
            logger.info(
                "[slot_transition] session_id=%s turn_id=%s from_slot=%r to_slot=%r reason=runtime_next source=%s",
                sid,
                turn_id,
                active_slot,
                runtime_next_slot,
                source,
            )
        else:
            self._advance_to_next_unfilled()
            runtime_next_slot = self.state.current_slot
            runtime_next_question = self._slot_question_text_for(runtime_next_slot, self.language)
            logger.info(
                "[slot_transition] session_id=%s turn_id=%s from_slot=%r to_slot=%r reason=advance_unfilled source=%s",
                sid,
                turn_id,
                active_slot,
                runtime_next_slot,
                source,
            )
        next_slot_done = time.monotonic()
        logger.info(
            "[next_slot_timing] session_id=%s turn_id=%s duration_ms=%s from_slot=%r to_slot=%r branch_reason=%s",
            sid,
            turn_id,
            int((next_slot_done - apply_done) * 1000),
            target_slot,
            runtime_next_slot,
            "screen_out" if screen_out_status else "normal",
        )
        logger.info(
            "[next_slot_compute] session_id=%s turn_id=%s from_slot=%r runtime_next_slot=%r branch_reason=%s",
            sid,
            turn_id,
            target_slot,
            runtime_next_slot,
            "screen_out" if screen_out_status else "normal",
        )
        logger.info(
            "[assistant_next_prompt] session_id=%s turn_id=%s slot=%r text=%r",
            sid,
            turn_id,
            runtime_next_slot,
            (runtime_next_question or ""),
        )
        return {
            "applied": True,
            "slot_id": target_slot,
            "value": normalized,
            "next_slot": runtime_next_slot,
            "next_question": runtime_next_question,
            "state_guard_ms": state_guard_ms,
            "slot_apply_ms": slot_apply_ms,
            "duration_ms": int((time.monotonic() - started) * 1000),
        }

    def validate_stage1_resolution(
        self,
        *,
        value: Any,
        reply_text: str,
        resolution: dict[str, Any],
    ) -> dict[str, Any]:
        result = {
            "can_apply": False,
            "value": value,
            "reply_text": (reply_text or "").strip(),
            "reason": "",
            "expected_next_slot": None,
            "expected_next_question": None,
        }
        proposed_next_slot = str(resolution.get("next_slot") or "").strip() or None
        if not resolution:
            result["reason"] = "missing_resolution"
            return result
        if resolution.get("needs_big_llm", True):
            result["reason"] = "needs_big_llm"
            return result
        if not resolution.get("should_advance_slot", False):
            result["reason"] = "should_not_advance"
            return result

        slot_id = self.state.current_slot
        shared = self._validate_slot_answer_runtime(
            slot_id=str(slot_id or ""),
            value=value,
            source="stage1",
            user_text="",
            resolution=resolution,
        )
        if not shared.get("valid"):
            result["reason"] = str(shared.get("reason") or "state_guard_invalid")
            return result
        value = shared.get("value")

        aff = str(resolution.get("affirmation_text") or "Great, thank you.").strip()
        if aff and not aff.endswith((".", "!", "?")):
            aff = f"{aff}."

        if slot_id == "language_pick":
            candidate = _normalise_value(value)
            lang = None
            if candidate in {"en", "english"}:
                lang = "en"
            elif candidate in {"es", "spanish", "espanol", "español"}:
                lang = "es"
            if lang is None:
                result["reason"] = "invalid_language_value"
                return result
            consent_text = self._consent_prompt(lang)
            if not consent_text:
                result["reason"] = "missing_consent_prompt"
                return result
            reply = result["reply_text"]
            if consent_text not in reply:
                reply = f"{aff} {consent_text}".strip() if aff else consent_text
            mentioned_q = self._find_configured_question_in_text(reply)
            if mentioned_q and mentioned_q != consent_text:
                # Rebuild completely; do not append onto an incorrect question.
                reply = f"{aff} {consent_text}".strip() if aff else consent_text
            result.update(
                {
                    "can_apply": True,
                    "value": lang,
                    "reply_text": reply,
                    "reason": "ok_language_pick",
                    "expected_next_slot": "consent",
                    "expected_next_question": consent_text or None,
                }
            )
            return result

        if slot_id == "consent":
            consent_answer = _detect_consent_answer(str(value))
            if consent_answer not in {"yes", "no"}:
                result["reason"] = "invalid_consent_value"
                return result
            if consent_answer == "yes":
                next_slot = self._peek_first_askable_slot()
                next_question = None
                if next_slot:
                    ns = _slot_by_id(self.state.config, next_slot)
                    if ns:
                        next_question = (
                            ns.get(f"question_text_{self.language}")
                            or ns.get("question_text_en")
                            or ""
                        ).strip() or None
                reply = result["reply_text"]
                if proposed_next_slot and proposed_next_slot != next_slot:
                    result["reason"] = (
                        f"stage1_next_slot_mismatch:{proposed_next_slot}->{next_slot}"
                    )
                    return result
                mentioned_q = self._find_configured_question_in_text(reply)
                if next_question:
                    if mentioned_q and mentioned_q != next_question:
                        # Rebuild from scratch to enforce exact expected question.
                        reply = f"{aff} {next_question}".strip() if aff else next_question
                    elif next_question not in reply:
                        reply = f"{aff} {next_question}".strip() if aff else next_question
                result.update(
                    {
                        "can_apply": True,
                        "value": consent_answer,
                        "reply_text": reply,
                        "reason": "ok_consent_yes",
                        "expected_next_slot": next_slot,
                        "expected_next_question": next_question,
                    }
                )
                return result
            decline = (
                "Understood. Thank you for your time, and have a great day."
                if self.language == "en"
                else "Entiendo. Gracias por su tiempo, que tenga un buen día."
            )
            reply = result["reply_text"] or decline
            result.update(
                {
                    "can_apply": True,
                    "value": "no",
                    "reply_text": reply,
                    "reason": "ok_consent_no",
                }
            )
            return result

        if not slot_id:
            result["reason"] = "missing_current_slot"
            return result
        slot = self._slot_definition(slot_id)
        if slot is None:
            result["reason"] = "unknown_current_slot"
            return result
        response_type = str(slot.get("response_type") or "").strip()
        if not response_type:
            result["reason"] = "missing_response_type"
            return result
        raw_value = value
        if response_type == "open_text":
            raw_value = str(raw_value or "").strip()
            if not raw_value:
                result["reason"] = "empty_open_text_value"
                return result
            klass = str(resolution.get("classification") or "")
            if klass in {"USER_QUESTION", "REPEAT_OR_EXPLAIN_REQUEST", "SESSION_CONTROL"}:
                result["reason"] = "open_text_question_or_followup"
                return result
            coerced = _coerce_slot_value(raw_value, slot=slot, config=self.state.config)
        else:
            if str(resolution.get("classification") or "") != "CLEAN_DIRECT_ANSWER":
                result["reason"] = "not_clean_direct_answer"
                return result
            if float(resolution.get("confidence", 0.0) or 0.0) < 0.85:
                result["reason"] = "low_confidence"
                return result
            coerced = _coerce_slot_value(_normalise_value(value), slot=slot, config=self.state.config)
        if coerced is None:
            result["reason"] = "invalid_slot_value"
            return result
        if slot_id == "q3_familiar_with_district" and coerced == "not_sure":
            coerced = "no"
        next_slot, next_question = self._predict_next_after_slot_fill(slot_id, coerced)
        if proposed_next_slot and proposed_next_slot != next_slot:
            result["reason"] = (
                f"stage1_next_slot_mismatch:{proposed_next_slot}->{next_slot}"
            )
            return result
        reply = result["reply_text"]
        mentioned_q = self._find_configured_question_in_text(reply)
        if next_question:
            if mentioned_q and mentioned_q != next_question:
                # Rebuild from scratch to prevent writing the wrong question.
                reply = f"{aff} {next_question}".strip() if aff else next_question
            elif next_question not in reply:
                reply = f"{aff} {next_question}".strip() if aff else next_question
        elif mentioned_q:
            # End/screen flows should not emit a random configured question.
            result["reason"] = "unexpected_question_in_stage1_response"
            return result
        result.update(
            {
                "can_apply": True,
                "value": coerced,
                "reply_text": reply,
                "reason": "ok_slot_fill",
                "expected_next_slot": next_slot,
                "expected_next_question": next_question,
            }
        )
        return result

    async def apply_validated_slot_resolution(
        self,
        *,
        user_text: str,
        value,
        reply_text: str,
        source: str,
        resolution: dict,
        turn_id: Optional[int] = None,
    ) -> AsyncIterator[tuple[str, str]]:
        text = (user_text or "").strip()
        if not text:
            return
        self.state.append_user(text)
        session_store.log_turn(self.state.session_id, "user", text, intent="stage1_validated_input")
        session_store.log_event(
            self.state.session_id,
            "parse",
            mode="stage1_resolution_apply",
            source=source,
            resolution=resolution,
            current_slot=self.state.current_slot,
        )

        slot_id = self.state.current_slot
        apply = await self.apply_slot_result(
            current_slot=slot_id,
            value=value,
            action="answer",
            reply_text=reply_text,
            source=source,
            stage1_resolution=resolution,
            stage2_tool_call=None,
            user_text=text,
            turn_id=turn_id,
            llm_slot_id=slot_id,
            llm_next_slot_id=resolution.get("next_slot") if isinstance(resolution, dict) else None,
        )
        session_store.log_event(
            self.state.session_id,
            "parse",
            mode="stage1_apply_result",
            applied=apply.get("applied"),
            reason=apply.get("reason"),
            slot_id=apply.get("slot_id"),
            value=apply.get("value"),
            next_slot=apply.get("next_slot"),
            turn_id=turn_id,
        )
        if not apply.get("applied"):
            return

        next_question = str(apply.get("next_question") or "").strip()
        reply = (reply_text or "").strip()
        if not reply:
            aff = str(resolution.get("affirmation_text") or "Thank you.").strip()
            if next_question:
                reply = f"{aff} {next_question}".strip()
            else:
                reply = aff
        if reply:
            self.state.append_assistant(reply)
            session_store.log_turn(self.state.session_id, "assistant", reply, intent="stage1_slot_advance")
            yield (reply, self.language)

    async def handle_user(
        self,
        text: str,
        *,
        turn_id: Optional[int] = None,
        turn_decision: Optional[dict] = None,
    ) -> AsyncIterator[tuple[str, str]]:
        """Process one text-chat participant turn end-to-end."""
        text = (text or "").strip()
        if not text:
            return
        # Open the per-turn LLM time budget. Optional follow-on requests (repair,
        # inline-answer) check this and bail to deterministic wording once the
        # turn has already spent its budget, so a slow model degrades into a
        # fast, human fallback.
        self._turn_llm_deadline = time.monotonic() + TURN_LLM_BUDGET_SECONDS
        self._turn_committed = False
        stage1_resolution = None
        if isinstance(turn_decision, dict):
            maybe_stage1 = turn_decision.get("stage1_resolution")
            if isinstance(maybe_stage1, dict):
                stage1_resolution = maybe_stage1
        stage1_route_to_big_llm = bool(
            stage1_resolution
            and (
                stage1_resolution.get("needs_big_llm", True)
                or not stage1_resolution.get("should_advance_slot", False)
                or stage1_resolution.get("classification") != "CLEAN_DIRECT_ANSWER"
            )
        )

        is_unclear_input = text == _UNCLEAR_INPUT_SENTINEL
        if is_unclear_input or not re.search(r"\w", text, re.UNICODE):
            logger.info(
                "[agent] empty-or-punctuation text routed to unclear-input "
                "session_id=%s slot=%r text=%r",
                self.state.session_id,
                self.state.current_slot,
                text[:120],
            )
            session_store.log_event(
                self.state.session_id,
                "parse",
                mode="empty_or_punctuation_unclear",
                slot=self.state.current_slot,
                dropped_text=text[:120],
            )
            async for clause in self._handle_unclear_input():
                yield clause
            return

        # Degenerate repetition can happen in text too, especially from pasted or
        # autocorrected input. Treat it as unclear unless the current answer is
        # numeric, where repetition can be a valid ZIP-like response.
        if self._is_degenerate_repetition(text) and not self._current_slot_is_numeric():
            logger.info(
                "[agent] repeated text routed to unclear-input "
                "session_id=%s slot=%r text=%r",
                self.state.session_id,
                self.state.current_slot,
                text[:120],
            )
            session_store.log_event(
                self.state.session_id,
                "parse",
                mode="repeated_text_unclear",
                slot=self.state.current_slot,
                dropped_text=text[:120],
            )
            async for clause in self._handle_unclear_input():
                yield clause
            return

        # Any usable text clears the unclear-message streak.
        self.state.unclear_message_streak = 0
        self.state.append_user(text)
        session_store.log_turn(self.state.session_id, "user", text, intent=None)
        # --- runtime invariants the LLM doesn't get to override ----------
        if self._asks_about_automation_identity(text):
            reply = self._participant_facing_text(self._automation_identity_reply())
            self.state.append_assistant(reply)
            session_store.log_turn(
                self.state.session_id,
                "assistant",
                reply,
                intent="automation_identity_disclosure",
            )
            yield (reply, self.language)
            return

        if self._explicit_end_session_request(text):
            bye = (
                "Entendido — he terminado la encuesta. Gracias por tu tiempo."
                if (self.language or "en").lower().startswith("es")
                else "Understood — I've ended the survey. Thanks for your time."
            )
            async for clause in self._emit_and_end(bye, status="declined_mid_survey"):
                yield clause
            return

        if self._explicit_question_refusal(text) and self._mark_slot_skipped(
            self.state.current_slot
        ):
            previous_slot = self.state.current_slot
            self._advance_to_next_unfilled()
            if self.state.is_done:
                bye = "No problem — that's the end of the survey. Thanks for your time."
                self.state.append_assistant(bye)
                session_store.log_turn(
                    self.state.session_id, "assistant", bye, intent="question_refused_complete"
                )
                yield (bye, self.language)
                return
            question = self._current_slot_question_text()
            reply = f"No problem — we'll skip that one. {question}".strip()
            self.state.append_assistant(reply)
            session_store.log_turn(
                self.state.session_id,
                "assistant",
                reply,
                intent=f"question_refused:{previous_slot}",
            )
            yield (reply, self.language)
            return

        if (not is_unclear_input) and self.contains_abuse(text):
            self.state.abuse_strikes += 1
            session_store.add_note(
                self.state.session_id, f"abuse strike {self.state.abuse_strikes}: {text[:80]}"
            )
            if self.state.abuse_strikes >= int(self.limits.get("max_abuse_strikes", 3)):
                bye = await self._compose_participant_line_via_llm(
                    task="End the chat politely after abusive language. One short sentence.",
                    retries=2,
                )
                if not bye:
                    bye = "I'll let you go. Take care."
                async for clause in self._emit_and_end(bye, status="abusive"):
                    yield clause
                return

        if self.state.on_hold:
            # A wake word always resumes. For a REGULAR "give me a sec" hold,
            # the participant coming back rarely says "hey" - they say "okay, I'm
            # back" / "go ahead" / just answer. Resume on ANY real utterance
            # (we only reach here after unclear-text/filler gates, so this is a
            # genuine message) rather than stranding them until the
            # 60s hold timeout ends the session. A person_switch hold ("let me
            # get them") stays strictly wake-word gated, since there we WANT to
            # ignore room chatter until the new person actually greets us.
            resume = self.is_wake_word(text)
            if not resume and self.state.hold_kind != "person_switch":
                resume = bool((text or "").strip()) and not self.is_filler_only(text)
            if resume:
                self.state.on_hold = False
                self.state.hold_started_at = None
                self.state.hold_kind = None
            else:
                # Stay quiet while on hold; runtime will keep the session open.
                return
        # Filler-only thinking text ("um", "uh", "hmm"). Participant is
        # thinking, NOT answering. We stay quiet and let them finish
        # their thought instead of forcing a re-ask. The dead-air
        # watchdog will eventually fire on true silence; until then
        # the participant owns the floor.
        if (
            (not is_unclear_input)
            and self.is_filler_only(text)
            and not self.state.on_hold
        ):
            session_store.log_event(
                self.state.session_id,
                "parse",
                mode="filler_only_quiet",
                slot=self.state.current_slot,
                user_text=text,
            )
            logger.info(
                f"[agent] filler-only utterance, staying quiet  "
                f"session_id={self.state.session_id}  user_text={text!r}"
            )
            return

        navigation_reply = self._handle_navigation_request(text)
        if navigation_reply:
            self.state.pending_satisfaction_confirmation = False
            self.state.satisfaction_confirm_slot = None
            self.state.append_assistant(navigation_reply)
            session_store.log_turn(
                self.state.session_id,
                "assistant",
                navigation_reply,
                intent="navigate_previous_question",
            )
            yield (navigation_reply, self.language)
            return

        # Common factual questions have configured, deterministic answers.
        # Handle them before asking the decision model when the participant did
        # not also answer the active slot. This prevents a side question such
        # as "what's this?" from being mistaken for an English selection and
        # prevents privacy questions from degrading into a generic clarify.
        active_slot_def = self._slot_definition(self.state.current_slot)
        active_candidate = self._derive_answer_candidate_from_text(active_slot_def, text)
        known_fact_answer = self._known_fact_answer_for_question(text)
        if known_fact_answer and active_candidate is None:
            active_question = self._current_slot_question_text()
            reask = self._brief_reask_for_slot(self.state.current_slot, active_question)
            reply = f"{known_fact_answer} {reask}".strip()
            reply = self._participant_facing_text(reply)
            self.state.append_assistant(reply)
            session_store.log_turn(
                self.state.session_id,
                "assistant",
                reply,
                intent="deterministic_side_question_answer",
            )
            yield (reply, self.language)
            return

        # NOTE: All answer resolution is LLM-mediated. Runtime validation may
        # verify/coerce values returned by Stage 1 or Stage 2, but runtime
        # must not directly infer answers from raw user_text.

        # --- ask the LLM what to do ------------------------------------------
        messages = self._build_messages_for_turn(
            is_unclear_input=is_unclear_input,
            turn_decision=turn_decision,
        )
        # The unclear-message confirmation only colors THIS turn's decision;
        # clear it now that the snapshot has captured it so later turns are
        # interpreted normally.
        self.state.pending_unclear_continue_confirmation = False
        # Same for the satisfaction / "okay to keep going?" confirmation: the
        # snapshot has captured it, so clear it now. It is re-set in
        # _apply_tool_call whenever this turn answers another participant question.
        self.state.pending_satisfaction_confirmation = False
        self.state.satisfaction_confirm_slot = None
        tool_call: Optional[dict[str, Any]] = None
        full_text = ""
        latency_ms = 0
        had_error: Optional[str] = None
        # defer_stage2_speech is now structurally enforced by the
        # guided-JSON request below: the model can only emit a JSON object
        # matching FILL_SLOT_JSON_SCHEMA, never free text. There is no
        # streaming loop and therefore no risk of writing a partial /
        # wrong-flow clause live. We keep the variables for the
        # downstream dispatch code which expects them.
        defer_stage2_speech = True
        deferred_clauses: list[str] = []

        # GUIDED-JSON REQUEST.
        # ----------------
        # Earlier iterations requested self.llm.chat(... tools=[FILL_SLOT_TOOL])
        # with tool_choice="auto" and parsed the resulting tool_calls
        # array. On Qwen3-4B + vLLM --tool-invocation-parser hermes that path
        # was unreliable in two distinct ways the field logs showed
        # repeatedly:
        #   * The model would produce a perfectly natural human reply
        #     ("Got it. What is the ZIP code of your home address?")
        #     as plain content with NO tool_calls field. The runtime
        #     then detected the configured next-slot question in the
        #     text, suppressed it as wrong-flow, threw away the
        #     answer, and re-asked the current question - looping
        #     forever on q1_age.
        #   * Switching to tool_choice="required" silently broke the
        #     server: empty content AND no parsed tool_call after
        #     3.5s of wasted decoding, and the participant got the
        #     generic "Sorry, I had trouble understanding" prompt.
        # Guided JSON via response_format={"type":"json_schema", ...}
        # uses outlines/xgrammar inside vLLM to constrain the model's
        # output token-by-token to a valid fill_slot decision. The
        # model literally cannot emit content that does not match
        # FILL_SLOT_JSON_SCHEMA, so we get a structured decision
        # (with a populated reply_text field) on every turn.
        try:
            result = await asyncio.wait_for(
                self.llm.chat_blocking(
                    messages=messages,
                    max_tokens=384,
                    # Keep a midpoint: enough variation to avoid repetitive
                    # robotic wording, but not so high that tool-invocation slot/action
                    # quality drifts on mixed answer+question turns.
                    temperature=0.62,
                    top_p=0.93,
                    presence_penalty=0.22,
                    disable_thinking=True,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "fill_slot_decision",
                            "schema": FILL_SLOT_JSON_SCHEMA,
                        },
                    },
                ),
                timeout=max(2.0, self._llm_time_left()),
            )
        except Exception as exc:
            # Hard ceiling hit (or an unexpected raise). Fall through the
            # normal had_error path so the participant gets a reply recovery
            # instead of a hang. chat_blocking itself returns {"error": ...}
            # on httpx timeouts, so this mainly catches the budget ceiling.
            logger.warning(
                "[agent] stage2 LLM request exceeded budget/failed session_id=%s err=%s",
                self.state.session_id,
                exc,
            )
            result = {"error": f"stage2_llm_unavailable: {exc}", "text": "", "latency_ms": 0}
        # From here on the turn parses the decision, mutates slot state, and
        # may send text. Mark it committed so another message cannot preempt
        # it mid-apply (which could half-write a slot).
        self._turn_committed = True
        latency_ms = int(result.get("latency_ms") or 0)
        if result.get("error"):
            had_error = str(result["error"])
        raw_json_text = (result.get("text") or "").strip()
        # The whole "content" body IS the JSON object. We still expose
        # it via full_text so the post-request logging stays informative
        # and the no-tool-invocation recovery branch can decide what to do
        # if parsing somehow fails.
        full_text = raw_json_text
        if not had_error and raw_json_text:
            try:
                parsed_args = json.loads(raw_json_text)
            except json.JSONDecodeError as exc:
                had_error = f"json_decode_error: {exc}; raw={raw_json_text[:200]!r}"
            else:
                if isinstance(parsed_args, dict):
                    # Some local LLMs still wrap the args inside a
                    # {"name":"fill_slot","arguments":{...}} envelope
                    # despite the schema. Unwrap it transparently.
                    if (
                        parsed_args.get("name") == "fill_slot"
                        and isinstance(parsed_args.get("arguments"), dict)
                    ):
                        parsed_args = parsed_args["arguments"]
                    # Drop null/empty optional fields so the downstream
                    # repair / state-guard logic does not have to special
                    # case them.
                    clean_args = {
                        k: v
                        for k, v in parsed_args.items()
                        if v not in (None, "")
                    }
                    if "action" in clean_args:
                        tool_call = {
                            "name": "fill_slot",
                            "arguments": clean_args,
                        }
                        # Clear full_text once we've successfully parsed
                        # the guided JSON into a tool_call. Otherwise
                        # the downstream dispatch sees full_text_clean
                        # = '{"action": ..., "reply_text": ...}'
                        # and tries to SPEAK that JSON string verbatim
                        # via _sanitize_stage2_text (the "elif
                        # full_text_clean" branch around L2523). With
                        # full_text cleared we fall through to the
                        # "tool_reply" branch which speaks the proper
                        # reply_text field.
                        full_text = ""
                    else:
                        had_error = (
                            f"guided_json_missing_action; raw={raw_json_text[:200]!r}"
                        )

        session_store.log_event(
            self.state.session_id,
            "llm",
            slot=self.state.current_slot,
            duration_ms=latency_ms,
            assistant_text=full_text[:400],
            tool_call=tool_call,
            error=had_error,
        )
        logger.info(
            "[stage2_result] session_id=%s turn_id=%s duration_ms=%s raw_reply=%r tool_call=%r",
            self.state.session_id,
            turn_id,
            latency_ms,
            (full_text or "")[:220],
            tool_call,
        )
        logger.info(
            "[stage2_timing] session_id=%s turn_id=%s slot=%r duration_ms=%s action=%r tool_slot_id=%r used=%s",
            self.state.session_id,
            turn_id,
            self.state.current_slot,
            latency_ms,
            _tool_action_from_payload(tool_call) if tool_call else "",
            (tool_call.get("arguments") or {}).get("slot_id") if isinstance(tool_call, dict) else None,
            bool(tool_call),
        )

        if had_error:
            self.state.consecutive_llm_errors += 1
            logger.warning(
                f"[agent] LLM error (streak={self.state.consecutive_llm_errors}): {had_error}"
            )
            # A repeated hard failure on the same slot means re-asking will
            # just re-fail and loop forever (the participant sees the same
            # question over and over). After the first recovery re-ask, the
            # next consecutive error forces forward progress: skip the slot
            # on normal questions, or wrap up warmly on a hard screening
            # gate, exactly like the stuck-slot breaker below.
            if self.state.consecutive_llm_errors >= 2:
                logger.warning(
                    "[agent] %d consecutive LLM errors on slot %r - forcing "
                    "progress instead of looping session_id=%s",
                    self.state.consecutive_llm_errors,
                    self.state.current_slot,
                    self.state.session_id,
                )
                self.state.consecutive_llm_errors = 0
                async for clause in self._force_progress_after_stuck_slot(
                    self.state.current_slot, turn_id
                ):
                    yield clause
                return
            async for clause in self._emit_recovery_prompt(intent="llm_error", prefer_state_prompt=True):
                yield clause
            return

        # Any turn that got this far produced a usable (non-error) result,
        # so the LLM is healthy again - clear the hard-failure streak.
        self.state.consecutive_llm_errors = 0

        if not full_text.strip() and tool_call is None:
            logger.warning(f"[agent] LLM returned empty response  session_id={self.state.session_id}")
            fallback_tool_call = self._fallback_tool_call_from_user_answer(text)
            if fallback_tool_call is not None:
                tool_call = fallback_tool_call
                session_store.log_event(
                    self.state.session_id,
                    "parse",
                    mode="llm_empty_recovered_obvious_answer",
                    slot=self.state.current_slot,
                    value=(fallback_tool_call.get("arguments") or {}).get("value"),
                    user_text=text,
                )
                logger.warning(
                    "[agent] recovered obvious answer after empty LLM response "
                    "session_id=%s slot=%r value=%r",
                    self.state.session_id,
                    self.state.current_slot,
                    (fallback_tool_call.get("arguments") or {}).get("value"),
                )
            else:
                async for clause in self._emit_recovery_prompt(intent="llm_empty", prefer_state_prompt=True):
                    yield clause
                return

        # Fallback: some local LLMs emit the fill_slot tool invocation as raw
        # JSON inside the reply text instead of as a real tool_calls
        # block. Extract it, treat it as a real tool invocation, and strip it
        # from the reply text so the participant does not see the JSON.
        if tool_call is None and full_text.strip():
            extracted, cleaned_text = _extract_tool_call_from_text(full_text)
            if extracted is not None:
                logger.warning(
                    f"[agent] recovered fill_slot tool_call from reply JSON  "
                    f"session_id={self.state.session_id}  user_text={text!r}  "
                    f"recovered_args={extracted.get('arguments')}"
                )
                tool_call = extracted
                full_text = cleaned_text

        # Secondary fallback: some models emit the tool invocation in
        # Python-request shape (fill_slot(action="wait", ...)). Recover it
        # the same way as the JSON shape so the participant never sees the
        # raw request.
        if tool_call is None and full_text.strip() and "fill_slot" in full_text:
            extracted_py, cleaned_text_py = _extract_python_expr_tool_decision(full_text)
            if extracted_py is not None:
                logger.warning(
                    f"[agent] recovered fill_slot tool_call from python-expression text  "
                    f"session_id={self.state.session_id}  user_text={text!r}  "
                    f"recovered_args={extracted_py.get('arguments')}"
                )
                tool_call = extracted_py
                full_text = cleaned_text_py

        # Tertiary fallback: bare-args JSON like
        #   {"action": "answer", "slot_id": "q1_age", "value": "yes",
        #    "next_slot_id": "q2_zip"}
        # where the local model dropped the {"name":"fill_slot",
        # "arguments":...} wrapper. _extract_tool_call_from_text
        # short-circuits without a "fill_slot" substring, so we run
        # the dedicated bare-args scanner.
        if tool_call is None and full_text.strip() and "{" in full_text:
            extracted_bare, cleaned_text_bare = _extract_bare_args_tool_call(full_text)
            if extracted_bare is not None:
                logger.warning(
                    f"[agent] recovered fill_slot tool_call from bare-args JSON  "
                    f"session_id={self.state.session_id}  user_text={text!r}  "
                    f"recovered_args={extracted_bare.get('arguments')}"
                )
                tool_call = extracted_bare
                full_text = cleaned_text_bare

        if tool_call:
            tool_action = _tool_action_from_payload(tool_call)
            tc_args = tool_call.get("arguments") or {}

            # Fast path: action="wait" means the agent decided the participant
            # is thinking/pausing and we should stay silent. We do not
            # speak, do not run validation, do not run follow-up. The
            # participant continues to own the floor.
            if tool_action == "wait":
                promoted_wait = self._maybe_promote_conversational_to_answer(
                    tool_call=tool_call,
                    pre_action_slot=self.state.current_slot,
                    user_text=text,
                )
                if promoted_wait is not None:
                    tool_call = promoted_wait
                    tool_action = _tool_action_from_payload(tool_call)
                    tc_args = tool_call.get("arguments") or {}
                else:
                    logger.info(
                        "[agent] wait action  session_id=%s slot=%r user_text=%r",
                        self.state.session_id,
                        self.state.current_slot,
                        text,
                    )
                    session_store.log_event(
                        self.state.session_id,
                        "parse",
                        mode="agent_wait",
                        slot=self.state.current_slot,
                        user_text=text,
                    )
                    # In text chat, wait means the participant appears to be pausing
                    # or thinking. Stay quiet and let them send the next message.
                    return

            # Snapshot the slot context BEFORE _apply_tool_call mutates state.
            pre_action_slot = self.state.current_slot
            pre_action_question = self._current_slot_question_text()
            pre_action_language = self.language

            # Structural repair: if the LLM produced an inconsistent tool
            # request (conversational action with a non-null value, OR a
            # no-advance conversational action that ignored a Stage 1
            # candidate_value for this slot), try a one-shot LLM repair
            # before applying. The repair sees only tool args + slot
            # context + Stage 1 resolution; it never inspects raw
            # user_text.
            repaired_tool_call, repair_meta = await self._repair_inconsistent_tool_call(
                tool_call=tool_call,
                pre_action_slot=pre_action_slot,
                stage1_resolution=stage1_resolution,
                user_text=text,
            )
            if repaired_tool_call is not None:
                logger.warning(
                    "[agent] repaired inconsistent tool_call  session_id=%s "
                    "old_action=%r old_value=%r new_action=%r new_value=%r "
                    "reason=%r",
                    self.state.session_id,
                    tool_action,
                    tc_args.get("value"),
                    _tool_action_from_payload(repaired_tool_call),
                    (repaired_tool_call.get("arguments") or {}).get("value"),
                    repair_meta.get("reason"),
                )
                session_store.log_event(
                    self.state.session_id,
                    "parse",
                    mode="stage2_tool_call_repaired",
                    old_action=tool_action,
                    old_value=tc_args.get("value"),
                    new_action=_tool_action_from_payload(repaired_tool_call),
                    new_value=(repaired_tool_call.get("arguments") or {}).get("value"),
                    reason=repair_meta.get("reason"),
                )
                tool_call = repaired_tool_call
                tool_action = _tool_action_from_payload(tool_call)
                tc_args = tool_call.get("arguments") or {}
            elif repair_meta.get("rejected"):
                # Repair could not produce a consistent request. Drop the
                # value/action mismatch into a controlled clarify so we
                # don't repeat the explanation forever.
                logger.warning(
                    "[agent] rejected inconsistent tool_call  session_id=%s "
                    "action=%r value=%r reason=%r",
                    self.state.session_id,
                    tool_action,
                    tc_args.get("value"),
                    repair_meta.get("reason"),
                )
                session_store.log_event(
                    self.state.session_id,
                    "parse",
                    mode="stage2_tool_call_rejected",
                    action=tool_action,
                    value=tc_args.get("value"),
                    reason=repair_meta.get("reason"),
                )
                async for clause in self._emit_recovery_line(
                    action="clarify",
                    pre_action_slot=pre_action_slot,
                    pre_action_question=pre_action_question,
                    intent="stage2_tool_call_rejected_recovery",
                ):
                    yield clause
                return

            # FILL-AND-CONFIRM: the participant may answer the current question AND
            # ask a side-question in one breath ("It is 93611. And what's the
            # objective of the survey?"). When that happens the model often
            # picks a no-advance conversational action (answer_user_question)
            # and leaves value=null, so the runtime re-asks a question the
            # participant already answered. If the participant's OWN words contain a
            # value that validates for the active slot, promote the turn to
            # action=answer: fill + confirm the value (riding along with the
            # answer to their side-question) and advance, instead of re-asking.
            promoted_tool_call = self._maybe_promote_conversational_to_answer(
                tool_call=tool_call,
                pre_action_slot=pre_action_slot,
                user_text=text,
            )
            if promoted_tool_call is not None:
                logger.info(
                    "[agent] promoted conversational->answer (participant answered + "
                    "asked) session_id=%s slot=%r old_action=%r value=%r",
                    self.state.session_id,
                    pre_action_slot,
                    tool_action,
                    (promoted_tool_call.get("arguments") or {}).get("value"),
                )
                session_store.log_event(
                    self.state.session_id,
                    "parse",
                    mode="stage2_promoted_answer_with_question",
                    old_action=tool_action,
                    slot=pre_action_slot,
                    value=(promoted_tool_call.get("arguments") or {}).get("value"),
                )
                tool_call = promoted_tool_call
                tool_action = _tool_action_from_payload(tool_call)
                tc_args = tool_call.get("arguments") or {}

            tool_reply = str(tc_args.get("reply_text") or "").strip()
            full_text_clean = full_text.strip()
            # participant_facing_text: prefer streamed assistant content (full_text),
            # then fall back to reply_text on the tool invocation. Local
            # tool-invocationing models often emit empty assistant content when
            # they emit a tool invocation, so reply_text carries the speech.
            participant_facing_text = full_text_clean or tool_reply
            reply_source = (
                "assistant_full_text" if full_text_clean
                else ("tool_reply_text" if tool_reply else "none")
            )

            # Repetition suppression for conversational actions: only
            # suppress when explicit metadata from a PRIOR Stage 2
            # explanatory turn (same slot, semantically similar user
            # question, substantially overlapping response) shows that
            # we are about to replay the same answer. This deliberately
            # never compares against the opener or ordinary slot
            # prompts, so the first real answer_user_question after the
            # opener is allowed to play.
            if (
                tool_action in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE
                and participant_facing_text
                and self._is_repeated_explanation(
                    candidate_text=participant_facing_text,
                    candidate_action=tool_action,
                    active_slot=pre_action_slot,
                    user_text=text,
                )
            ):
                logger.info(
                    "[agent] suppressing repeated org explanation  session_id=%s "
                    "active_slot=%r action=%r",
                    self.state.session_id,
                    pre_action_slot,
                    tool_action,
                )
                # This suppressed repeat is still a non-advancing turn on the
                # same slot - it MUST count toward the stuck-loop breaker.
                # Previously this path returned before _update_reask_counter,
                # so a participant stuck on one question (the Heritage Center loop)
                # could be re-asked indefinitely without ever tripping the
                # force-progress safety net. Count it like a clarify, then
                # break out if we have now asked too many times.
                self._update_reask_counter(
                    pre_action_slot, {"action": tool_action, "applied": False}
                )
                max_reasks = int(self.limits.get("max_consecutive_reasks", 5))
                if (
                    max_reasks > 0
                    and self.state.reask_tracked_slot == pre_action_slot
                    and self.state.times_reasked_current_slot >= max_reasks
                ):
                    logger.warning(
                        "[agent] slot %r stuck after %d re-asks (repeated-"
                        "explanation path) - forcing progress session_id=%s",
                        pre_action_slot,
                        self.state.times_reasked_current_slot,
                        self.state.session_id,
                    )
                    async for clause in self._force_progress_after_stuck_slot(
                        pre_action_slot, turn_id
                    ):
                        yield clause
                    return
                # A suppressed repeat of an answer to a participant question is still
                # a question deviation: set the confirm flag, count it, and wrap
                # up warmly if the participant has now asked too many times.
                if (
                    tool_action == "answer_user_question"
                    and self.state.consent == "yes"
                    and pre_action_slot not in {"language_pick", "consent"}
                ):
                    self.state.pending_satisfaction_confirmation = True
                    self.state.satisfaction_confirm_slot = pre_action_slot
                    self.state.consecutive_user_questions += 1
                    max_user_questions = int(
                        self.limits.get("max_user_question_deviations", 3)
                    )
                    if (
                        max_user_questions > 0
                        and self.state.consecutive_user_questions >= max_user_questions
                    ):
                        async for clause in self._end_session_after_repeated_questions(
                            turn_id
                        ):
                            yield clause
                        return
                if tool_action == "answer_user_question":
                    short_reask = await self._compose_recovery_via_llm(
                        action="answer_user_question",
                        pre_action_slot=pre_action_slot,
                        pre_action_question=pre_action_question,
                    )
                else:
                    short_reask = await self._compose_recovery_via_llm(
                        action="clarify",
                        pre_action_slot=pre_action_slot,
                        pre_action_question=pre_action_question,
                    )
                if short_reask:
                    yield (short_reask, self.language)
                    self.state.append_assistant(short_reask)
                    session_store.log_turn(
                        self.state.session_id,
                        "assistant",
                        short_reask,
                        intent="stage2_repeated_explanation_suppressed",
                    )
                    session_store.log_event(
                        self.state.session_id,
                        "parse",
                        mode="stage2_repeated_explanation_suppressed",
                        active_slot=pre_action_slot,
                        action=tool_action,
                    )
                    return

            # Record the explanation metadata NOW, before we yield the
            # potentially long answer. If another message arrives before the
            # turn finishes, this still prevents the next turn from replaying
            # the same explanation verbatim.
            if (
                tool_action in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE
                and participant_facing_text
            ):
                self._record_explanation_emitted(
                    slot_id=pre_action_slot,
                    user_text=text,
                    response_text=participant_facing_text,
                    action=tool_action,
                )

            logger.info(
                f"[agent] LLM tool_call received  session_id={self.state.session_id}  "
                f"user_text={text!r}  current_slot={self.state.current_slot!r}  "
                f"action={tool_action!r}  slot_id={tc_args.get('slot_id')!r}  "
                f"value={tc_args.get('value')!r}  "
                f"next_slot_id={tc_args.get('next_slot_id')!r}  "
                f"reply_chars={len(participant_facing_text)} "
                f"reply_source={reply_source}"
            )

            apply_result = await self._apply_tool_call(
                tool_call,
                user_text=text,
                turn_id=turn_id,
                stage1_resolution=stage1_resolution,
            )
            self._update_reask_counter(pre_action_slot, apply_result)
            # Runtime re-ask cap: if the participant has been stuck on the same
            # question for too many non-advancing turns, stop looping. We
            # break the loop deterministically (the LLM owns the wording
            # everywhere else, but here we MUST guarantee forward progress so
            # a single unanswerable question can never trap the whole request).
            max_reasks = int(self.limits.get("max_consecutive_reasks", 5))
            if (
                max_reasks > 0
                and self.state.reask_tracked_slot == pre_action_slot
                and self.state.times_reasked_current_slot >= max_reasks
            ):
                logger.warning(
                    "[agent] slot %r stuck after %d re-asks - forcing progress "
                    "session_id=%s",
                    pre_action_slot,
                    self.state.times_reasked_current_slot,
                    self.state.session_id,
                )
                async for clause in self._force_progress_after_stuck_slot(
                    pre_action_slot, turn_id
                ):
                    yield clause
                return
            # Participant-question deviation cap. Answering an in-scope question is
            # fine once or twice, but if the participant keeps asking questions
            # (instead of confirming "okay to keep going" or actually
            # answering) we wrap up warmly rather than circling forever. The
            # counter resets the moment they re-engage (answer / ask to
            # continue). Scoped to the actual survey so language/consent keep
            # their own retry handling.
            if self.state.consent == "yes":
                if tool_action == "answer_user_question":
                    self.state.consecutive_user_questions += 1
                    # Mirror the suppressed-repeat path: once we've answered a
                    # participant's question on a real survey slot, the next thing
                    # they say is a reply to our hand-back check ("ready to keep
                    # going?"). Flagging it makes the runtime/prompt treat their
                    # next utterance as that reply, so as deviations stack up the
                    # agent naturally pivots to "do you want to continue?"
                    # instead of mechanically re-pushing the same slot. Gates
                    # (language/consent) keep their own retry handling.
                    if pre_action_slot not in {"language_pick", "consent"}:
                        self.state.pending_satisfaction_confirmation = True
                        self.state.satisfaction_confirm_slot = pre_action_slot
                elif (
                    tool_action in _SLOT_ADVANCE_ACTIONS
                    or tool_action == "repeat_question"
                ):
                    self.state.consecutive_user_questions = 0
                max_user_questions = int(
                    self.limits.get("max_user_question_deviations", 3)
                )
                if (
                    tool_action == "answer_user_question"
                    and max_user_questions > 0
                    and self.state.consecutive_user_questions >= max_user_questions
                ):
                    logger.warning(
                        "[agent] participant asked %d questions in a row without "
                        "engaging - wrapping up session_id=%s",
                        self.state.consecutive_user_questions,
                        self.state.session_id,
                    )
                    async for clause in self._end_session_after_repeated_questions(
                        turn_id
                    ):
                        yield clause
                    return
            answer_apply_ok = (
                tool_action == "answer"
                and bool((apply_result or {}).get("applied"))
            )
            allowed_next_question = (
                str((apply_result or {}).get("next_question") or "").strip()
                if answer_apply_ok
                else ""
            )
            if tool_action == "answer" and not bool((apply_result or {}).get("applied")):
                logger.warning(
                    "[stage2_apply_rejected] session_id=%s turn_id=%s reason=%s current_slot=%r llm_slot_id=%r value=%r",
                    self.state.session_id,
                    turn_id,
                    (apply_result or {}).get("reason"),
                    self.state.current_slot,
                    tc_args.get("slot_id"),
                    tc_args.get("value"),
                )
                current_slot = self.state.current_slot or pre_action_slot
                current_question = self._current_slot_question_text() or pre_action_question
                # This path fires because we COULDN'T use the participant's answer
                # (validation/slot-id rejection). Frame it as a clarification
                # ("sorry, I didn't catch that, what's your ZIP?") rather than
                # restating the bare question, which sounds like we ignored
                # them.
                recovery = ""
                reject_reason = str((apply_result or {}).get("reason") or "")
                rejected_slot_id = str(tc_args.get("slot_id") or "").strip()

                def _slot_is_filled(sid: str) -> bool:
                    if not sid:
                        return False
                    if sid == "consent":
                        return self.state.consent is not None
                    if sid == "language_pick":
                        return bool(self.state.language)
                    return self.state.slots.get(sid) is not None

                if (
                    current_slot
                    and current_question
                    and reject_reason == "wrong_slot_id"
                    and rejected_slot_id
                    and rejected_slot_id != current_slot
                    and _slot_is_filled(rejected_slot_id)
                ):
                    # The model tried to (re)answer a slot we ALREADY have - the
                    # participant is referencing info already given (e.g. they read us
                    # re-ask for the ZIP they just gave and say "I told you my zip
                    # code"). Saying "Sorry, I didn't catch that" here is wrong and
                    # robotic - we DID get their message, we just already have it. Briefly
                    # confirm we've got it and steer to the CURRENT question.
                    reask = await self._compose_recovery_via_llm(
                        action="clarify",
                        pre_action_slot=current_slot,
                        pre_action_question=current_question,
                        user_text=text,
                    )
                    # The model mis-slotted, but the participant's ACTUAL turn may
                    # carry a real in-scope question (e.g. they said "yes, but
                    # what is the objective of the survey" and the model wrongly
                    # re-filled the ZIP). Don't drop their question - answer it
                    # first, then steer back to the current question. Falls back
                    # to the plain "already have that" lead when there's no
                    # question to answer.
                    inline = ""
                    if self._text_has_question(text):
                        inline = await self._compose_inline_answer(text)
                    if inline and reask:
                        recovery = await self._compose_participant_line_via_llm(
                            task=(
                                f"One chat bubble: answer {inline!r}, "
                                f"then steer back: {reask!r}"
                            ),
                            retries=2,
                        ) or f"{inline} {reask}".strip()
                    elif inline:
                        recovery = inline
                    else:
                        recovery = reask
                if (
                    not recovery
                    and current_slot
                    and current_question
                    and reject_reason == "open_text_question_or_navigation"
                    and self._text_has_question(text)
                ):
                    inline = self._known_fact_answer_for_question(text)
                    if inline:
                        recovery = f"{inline} {current_question}".strip()
                if not recovery and current_slot and current_question:
                    _reflect_slot_def = self._slot_definition(current_slot) or {}
                    _reflect_ok = _reflect_slot_def.get("response_type") == "zip_code"
                    partial_value = (
                        str(tc_args.get("value") or "").strip()
                        if reject_reason == "invalid_slot_value" and _reflect_ok
                        else ""
                    )
                    recovery = await self._compose_recovery_via_llm(
                        action="clarify",
                        pre_action_slot=current_slot,
                        pre_action_question=current_question,
                        partial_value=partial_value,
                        user_text=text,
                    )
                if not recovery:
                    recovery = await self._compose_recovery_via_llm(
                        action="clarify",
                        pre_action_slot=current_slot,
                        pre_action_question=current_question,
                        user_text=text,
                    )
                if recovery:
                    yield (recovery, self.language)
                    self.state.append_assistant(recovery)
                    session_store.log_turn(
                        self.state.session_id,
                        "assistant",
                        recovery,
                        intent="stage2_apply_rejected_recovery",
                    )
                return

            emitted_anything = False
            reply_chunks: list[str] = []
            # When set, an advancing acknowledgement to be fused with the next
            # question into one smooth utterance (see the answer/consent branch).
            advance_ack_fuse: Optional[str] = None

            def _sanitize_stage2_text(raw: str) -> str:
                text_out = self._strip_think(raw or "").strip()
                if not text_out:
                    return ""
                # Defensive: strip any leftover fill_slot(...) request
                # shapes that managed to survive the tool-invocation
                # recovery. The participant must never see raw tool
                # syntax.
                if "fill_slot" in text_out:
                    text_out = _PY_EXPR_FILL_SLOT_RE.sub("", text_out)
                    _, text_out = _extract_tool_call_from_text(text_out)
                    text_out = text_out.strip()
                # Also scrub bare-args JSON like
                #   {"action": "answer", "slot_id": "...", "value": "...", ...}
                # that some local models emit instead of a real tool
                # request. the text output can fail on a leading '{', so we must
                # remove it before any text reaches the synthesizer.
                if "{" in text_out:
                    _, text_out = _extract_bare_args_tool_call(text_out)
                    text_out = text_out.strip()
                if not text_out:
                    return ""
                text_out = self._strip_help_desk_offers(text_out)
                if not text_out:
                    return ""
                if answer_apply_ok:
                    text_out = self._strip_wrong_configured_questions_from_text(
                        text_out,
                        allowed_next_question,
                    )
                    text_out = self._strip_unapproved_question_sentences(
                        text_out,
                        allowed_next_question,
                    )
                return text_out.strip()

            if defer_stage2_speech and deferred_clauses:
                # Legacy deferred-speech path (kept for rollback). Each
                # clause is sanitized once before being reply.
                for clause in deferred_clauses:
                    clause_clean = _sanitize_stage2_text(clause)
                    if clause_clean:
                        logger.info(
                            "[stage2_reply_text] session_id=%s turn_id=%s action=%r text=%r",
                            self.state.session_id,
                            turn_id,
                            tool_action,
                            clause_clean[:220],
                        )
                        yield (clause_clean, self.language)
                        emitted_anything = True
                        reply_chunks.append(clause_clean)
                if emitted_anything and full_text_clean:
                    emitted_text = " ".join([c for c in reply_chunks if c]).strip() or _sanitize_stage2_text(full_text_clean)
                    self.state.append_assistant(emitted_text)
                    session_store.log_turn(
                        self.state.session_id,
                        "assistant",
                        emitted_text,
                        intent="llm",
                    )
            elif full_text_clean:
                # Streaming-first path: the runner has already started
                # playing the clauses we yielded inside the token loop
                # above. We must NOT yield full_text again or the
                # participant sees the answer twice. Just record what we
                # said for history.
                full_text_safe = _sanitize_stage2_text(full_text_clean)
                if full_text_safe:
                    logger.info(
                        "[stage2_reply_text] session_id=%s turn_id=%s action=%r text=%r",
                        self.state.session_id,
                        turn_id,
                        tool_action,
                        full_text_safe[:220],
                    )
                    self.state.append_assistant(full_text_safe)
                    session_store.log_turn(
                        self.state.session_id,
                        "assistant",
                        full_text_safe,
                        intent="llm",
                    )
                    emitted_anything = True
                    reply_chunks.append(full_text_safe)
            elif tool_reply and (
                tool_action in {"screen_out", "end_session"}
                and apply_result is not None
                and not bool(apply_result.get("applied"))
            ):
                # A terminal action (screen_out / end_session) was
                # rejected by the runtime. The tool's reply_text
                # is a goodbye ("Thank you, we'll be in touch") that must NOT be
                # shown, or the participant gets an ending cue while we actually stay
                # on the slot. The queued recovery re-ask (_pending_recovery_text)
                # handles this turn instead.
                logger.info(
                    "[agent] suppressed rejected terminal reply_text "
                    "session_id=%s turn_id=%s action=%r reason=%r text=%r",
                    self.state.session_id,
                    turn_id,
                    tool_action,
                    (apply_result or {}).get("reason"),
                    (tool_reply or "")[:120],
                )
            elif tool_reply:
                tool_reply_safe = self._safe_participant_text(
                    tool_reply,
                    pre_action_question=pre_action_question,
                )
                tool_reply_safe = self._participant_facing_text(
                    _sanitize_stage2_text(tool_reply_safe)
                )
                terminal_turn = bool(self.state.is_done)
                if terminal_turn and pre_action_slot == "closeout_link_request":
                    if self.state.slots.get("closeout_link_request") == "yes":
                        tool_reply_safe = (
                            "Great — we'll send you the link. Thanks for your time!"
                        )
                    else:
                        tool_reply_safe = "Thanks for your time!"
                    advance_ack_fuse = None
                elif terminal_turn:
                    tool_reply_safe = self._strip_question_sentences(tool_reply_safe)
                    tool_reply_safe = self._trim_to_brief(tool_reply_safe, max_sentences=2)
                    advance_ack_fuse = None
                elif answer_apply_ok and pre_action_slot in {"language_pick", "consent"}:
                    # Gate transitions are runtime-owned. The model sometimes
                    # invents a later survey prompt in reply_text; keep the
                    # transition controlled, but do not drop a side question
                    # that came with a valid gate answer.
                    inline_answer = ""
                    if self._text_has_question(text):
                        inline_answer = self._substantive_side_answer_from_reply(
                            tool_reply_safe, text
                        )
                        if not inline_answer:
                            inline_answer = self._known_fact_answer_for_question(text)
                        if not inline_answer:
                            composed_inline = await self._compose_inline_answer(text)
                            inline_answer = self._substantive_side_answer_from_reply(
                                composed_inline, text
                            )
                    if inline_answer:
                        tool_reply_safe = self._participant_facing_text(inline_answer)
                    else:
                        tool_reply_safe = self._vary_move_forward_ack(
                            "Okay." if self.language == "en" else "Bien.",
                            self.language,
                        )
                    advance_ack_fuse = tool_reply_safe
                if terminal_turn:
                    pass
                elif tool_action in {"answer", "consent_yes", "consent_no"}:
                    if advance_ack_fuse:
                        pass
                    elif (
                        self._bot_text_includes_question(tool_reply_safe)
                        and not self._text_has_question(text)
                    ):
                        # Model wrote a complete flowing text turn — use as-is.
                        advance_ack_fuse = None
                    elif self._text_has_question(text):
                        inline_answer = self._substantive_side_answer_from_reply(
                            tool_reply_safe, text
                        )
                        if not inline_answer:
                            inline_answer = self._known_fact_answer_for_question(text)
                        if not inline_answer:
                            inline_answer = await self._compose_inline_answer(text)
                        if inline_answer:
                            logger.info(
                                "[agent] inline-answer attached to advance "
                                "session_id=%s slot=%r action=%r",
                                self.state.session_id,
                                pre_action_slot,
                                tool_action,
                            )
                            # Lead with the actual answer to their question.
                            # Do NOT append a reaction ack ("Ah, okay.") here -
                            # the participant asked something, so a content-free
                            # reaction tacked on the end reads as if we ignored
                            # them. The answer itself is the acknowledgement;
                            # the runtime then adds the next survey prompt.
                            tool_reply_safe = self._participant_facing_text(inline_answer)
                        else:
                            # _fuse_lead_in owns the full ack pipeline now:
                            # language-clause scrub, question stripping, AND the
                            # verbatim-repeat guard on the final short ack.
                            advance_ack_fuse = self._fuse_lead_in(
                                tool_reply_safe, allowed_next_question, self.language
                            )
                            tool_reply_safe = advance_ack_fuse
                    else:
                        advance_ack_fuse = self._fuse_lead_in(
                            tool_reply_safe, allowed_next_question, self.language
                        )
                        tool_reply_safe = advance_ack_fuse
                elif tool_action in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE:
                    # Conversational reply (answering a question, clarifying,
                    # redirecting). The prompt asks for one short sentence; this
                    # is the deterministic backstop so a runaway paragraph never
                    # turns into a 15-20s monologue the participant can't escape.
                    # A clarify gets one extra sentence: its whole point is to
                    # offer the participant the options to pick from, and a 2-sentence
                    # cap was lopping those off (reaction kept, options dropped).
                    _trim_sentences = 4 if tool_action == "clarify" else 3
                    # When the model ANSWERS a participant's question (or redirects an
                    # off-topic one) it is told to close with its OWN short
                    # hand-back ("...does that sound good?"). Preserve that
                    # trailing question instead of letting the trim drop it -
                    # otherwise the runtime has to staple a canned check-in,
                    # which is the robotic double-question we want gone.
                    _keep_tail = tool_action in {
                        "answer_user_question",
                        "redirect_off_topic",
                        "acknowledge_off_topic",
                    }
                    trimmed = self._trim_to_brief(
                        tool_reply_safe,
                        max_sentences=_trim_sentences,
                        preserve_trailing_question=_keep_tail,
                    )
                    if trimmed != tool_reply_safe:
                        logger.info(
                            "[agent] trimmed long conversational reply "
                            "session_id=%s action=%r from=%d to=%d",
                            self.state.session_id,
                            tool_action,
                            len(tool_reply_safe),
                            len(trimmed),
                        )
                    tool_reply_safe = trimmed
                if tool_reply_safe and advance_ack_fuse:
                    # Hold the advancing acknowledgement - the follow-up will
                    # fuse it onto the front of the next question so the participant
                    # sees one smooth message ("Okay, cool. Are you eighteen or
                    # older?") instead of an ack, a synthesis gap, then the
                    # question. We deliberately do NOT yield or record it here;
                    # the follow-up records the fused line.
                    logger.info(
                        "[stage2_reply_text] session_id=%s turn_id=%s action=%r text=%r fused=1",
                        self.state.session_id,
                        turn_id,
                        tool_action,
                        tool_reply_safe[:220],
                    )
                elif tool_reply_safe:
                    logger.info(
                        "[stage2_reply_text] session_id=%s turn_id=%s action=%r text=%r",
                        self.state.session_id,
                        turn_id,
                        tool_action,
                        tool_reply_safe[:220],
                    )
                    yield (tool_reply_safe, self.language)
                    self.state.append_assistant(tool_reply_safe)
                    session_store.log_turn(
                        self.state.session_id,
                        "assistant",
                        tool_reply_safe,
                        intent="llm_tool_reply_text",
                    )
                    emitted_anything = True
                    reply_chunks.append(tool_reply_safe)

            # Follow-up enforces runtime-owned prompt guarantees. For
            # conversational non-advance actions it usually stays silent once
            # participant-facing text was already shown; for accepted answer
            # advances it can still append the runtime next prompt.
            async for clause in self._emit_slot_followup_if_needed(
                tool_call=tool_call,
                reply_text=" ".join([c for c in reply_chunks if c]).strip(),
                pre_action_slot=pre_action_slot,
                pre_action_question=pre_action_question,
                pre_action_language=pre_action_language,
                emitted_anything=emitted_anything,
                apply_result=apply_result,
                lead_in=(advance_ack_fuse or ""),
            ):
                yield clause
                emitted_anything = True
                reply_chunks.append(clause[0] if isinstance(clause, tuple) else str(clause))

            # If this turn actually emitted an explanatory answer (a
            # conversational action that stays on the same slot), record
            # the pair (slot, user_question_canon, response_canon) so a
            # genuine second answer to the same question on the same
            # slot can be suppressed next turn. We only record on
            # success - this prevents the opener from ever serving as a
            # suppression baseline.
            if (
                emitted_anything
                and tool_action in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE
                and participant_facing_text
            ):
                self._record_explanation_emitted(
                    slot_id=pre_action_slot,
                    user_text=text,
                    response_text=participant_facing_text,
                    action=tool_action,
                )

            # Final guardrail: if an action that should always produce
            # speech wound up silent, emit a safe recovery rather than a
            # bare slot repeat.
            if not emitted_anything and tool_action in {
                "answer_user_question",
                "clarify",
                "repeat_question",
                "redirect_off_topic",
                "acknowledge_off_topic",
                "abuse_warning",
                "followup_request",
                "opt_out_confirm",
                "decline_mid_survey_confirm",
            }:
                async for clause in self._emit_recovery_line(
                    action=tool_action,
                    pre_action_slot=pre_action_slot,
                    pre_action_question=pre_action_question,
                    intent="tool_call_recovery",
                ):
                    yield clause
                    session_store.log_event(
                        self.state.session_id,
                        "parse",
                        mode="tool_call_empty_text_recovered",
                        action=tool_action,
                        pre_action_slot=pre_action_slot,
                        current_slot=self.state.current_slot,
                    )
        else:
            # LLM produced reply text but no tool_call (and none recoverable
            # from text). Never infer slot answers from raw user_text here.
            suppressed_text = (full_text or "").strip()
            configured_q = self._find_configured_question_in_text(suppressed_text)
            current_q = self._get_active_question_for_recovery(turn_decision=turn_decision)
            active_slot = self._get_active_slot_for_recovery(turn_decision=turn_decision)
            should_suppress = bool(configured_q and current_q and configured_q != current_q)
            if should_suppress:
                logger.warning(
                    "[agent] suppressing stage2 no-tool-invocation stale question  session_id=%s "
                    "current_slot=%r configured_question=%r current_question=%r",
                    self.state.session_id,
                    self.state.current_slot,
                    configured_q,
                    current_q,
                )
            logger.warning(
                f"[agent] LLM produced text but NO tool_call  "
                f"session_id={self.state.session_id}  user_text={text!r}  "
                f"current_slot={self.state.current_slot!r} active_slot={active_slot!r} "
                f"safe_text_emitted={'no' if should_suppress or not suppressed_text else 'yes'} "
                f"reply_text={suppressed_text[:200]!r}"
            )

            safe_text_emitted = False
            if suppressed_text and not should_suppress:
                # Speak the LLM's text verbatim. Do NOT advance any slot.
                yield (suppressed_text, self.language)
                self.state.append_assistant(suppressed_text)
                session_store.log_turn(
                    self.state.session_id,
                    "assistant",
                    suppressed_text,
                    intent="stage2_no_tool_call_safe_text",
                )
                safe_text_emitted = True
                # The LLM produced acknowledgement-shaped text ("Got it.",
                # "Thanks.", "Okay.") but did NOT emit a tool invocation, which
                # means it never decided which slot to advance. Without a
                # follow-up the runtime stalls on the current slot with no
                # reply question, the participant sees only the affirmation
                # and goes silent. Re-ask the current configured question
                # so the conversation keeps moving instead of dying after
                # "Got it."
                async for clause in self._emit_recovery_prompt(
                    intent="llm_no_tool_call_after_text",
                    prefer_state_prompt=True,
                ):
                    yield clause
            else:
                # Either no useful text, or text mentions the wrong configured
                # question. Use a config/persona-driven recovery for the
                # currently active slot.
                emitted_recovery = False
                async for clause in self._emit_recovery_line(
                    action="clarify",
                    pre_action_slot=active_slot,
                    pre_action_question=current_q or "",
                    intent="stage2_no_tool_call_recovered",
                ):
                    emitted_recovery = True
                    yield clause
                if not emitted_recovery:
                    async for clause in self._emit_recovery_prompt(
                        intent="llm_no_tool_call", prefer_state_prompt=True
                    ):
                        yield clause

            session_store.log_event(
                self.state.session_id,
                "parse",
                mode="stage2_no_tool_call",
                current_slot=self.state.current_slot,
                active_stage1_slot=active_slot,
                user_text=text,
                safe_text_emitted=safe_text_emitted,
                suppressed_text=suppressed_text if should_suppress else "",
                rejection_reason=("wrong_configured_question" if should_suppress else None),
            )

    # ------------------------------------------------------------------ silence tick
    def runtime_status(self) -> Optional[dict]:
        """requested by the orchestrator on every silence tick. Returns a
        ``{"terminate": True, "status": ...}`` dict when a runtime
        invariant fires (hold timeout, dead-air, etc.) so the
        orchestrator can hang up; ``None`` otherwise."""
        now = time.time()

        if self.state.on_hold and self.state.hold_started_at is not None:
            limit = int(self.limits.get("regular_hold_max_seconds", 60))
            if self.state.hold_kind == "person_switch":
                limit = int(self.limits.get("person_switch_hold_max_seconds", limit))
            if now - self.state.hold_started_at >= limit:
                return {
                    "terminate": True,
                    "status": "interrupted_no_response",
                    "say": self._natural_pick(
                        [
                            "Looks like now's not a great time, so I'll try you again later. Take care.",
                            "I'll catch you another time. Have a good one.",
                            "No worries, I'll reach out again another time. Take care.",
                        ],
                        [
                            "Parece que no es buen momento, lo intentaré más tarde. Que esté bien.",
                            "Le llamo en otro momento. Que tenga buen día.",
                            "No hay problema, lo intento en otra ocasión. Cuídese.",
                        ],
                    ),
                }

        # Dead-air watchdog. Fires every `dead_air_seconds` after the last
        # turn (user or assistant). After `dead_air_retries` pokes without a
        # user reply, terminate the request so we don't loop "are you still
        # there?" forever.
        dead_air_seconds = float(self.limits.get("dead_air_seconds", 10))
        max_pokes = int(self.limits.get("dead_air_retries", 1))
        idle = now - max(self.state.last_user_at, self.state.last_assistant_at)
        if idle >= dead_air_seconds and not self.state.on_hold:
            # If a previous poke fired AND the user has reply since then,
            # `append_user` already reset the counter to 0; otherwise we
            # treat this as the next consecutive miss.
            if self.state.dead_air_pokes >= max_pokes:
                bye = self._natural_pick(
                    [
                        "I seem to have lost you, so I'll let you go. Take care.",
                        "Looks like we got cut off, so I'll let you go. Have a good day.",
                        "I'll let you go for now and try again another time. Take care.",
                    ],
                    [
                        "Parece que se cortó, así que le dejo ir. Que esté bien.",
                        "Creo que le perdí, le dejo ir por ahora. Que tenga buen día.",
                        "Le dejo ir y lo intento en otro momento. Cuídese.",
                    ],
                )
                return {
                    "terminate": True,
                    "status": "dead_air_ended",
                    "say": bye,
                }
            self.state.dead_air_pokes += 1
            self.state.last_dead_air_poke_at = now
            self.state.last_assistant_at = now  # arm the next poke window
            logger.info(
                f"[agent] dead-air poke {self.state.dead_air_pokes}/{max_pokes}  "
                f"session_id={self.state.session_id}  idle={int(idle)}s"
            )
            return {
                "terminate": False,
                "say": self._dead_air_poke_line(),
            }

        return None

    def _dead_air_poke_line(self) -> str:
        """Pick a short, human dead-air check-in from rotating pools.

        Dead-air means the participant has not sent another usable message. Do
        a gentle presence check, and if a question is on the table, optionally
        offer to repeat it. This is a deterministic safety-net line because
        there is no participant message for the LLM to react to.
        """
        has_question = bool(self._current_slot_question())
        if self.state.dead_air_pokes <= 1:
            en = [
                "Still there?",
                "Still with me?",
                "Hello — you still around?",
                "Did I lose you for a sec?",
            ]
            es = [
                "¿Sigue ahí?",
                "¿Sigue conmigo?",
                "Hola, ¿todavía está?",
                "Perdón, ¿se fue un momento?",
            ]
            if has_question:
                en.append("Still there? Happy to repeat the last question.")
                es.append("¿Sigue ahí? Puedo repetir la última pregunta.")
        else:
            en = [
                "Still there?",
                "Hello — still around?",
                "Did I lose you?",
                "Still with me?",
            ]
            es = [
                "¿Sigue ahí?",
                "Hola, ¿todavía está?",
                "Perdón, ¿se fue?",
                "¿Sigue conmigo?",
            ]
        return self._natural_pick(en, es)

    async def force_end(self, status: str, error: Optional[str] = None) -> None:
        self.state.is_done = True
        self.state.final_status = status
        self.state.final_error = error
        session_store.finish_session(self.state.session_id, status=status, error=error)

    # ------------------------------------------------------------------ helpers
    def _build_messages_for_turn(
        self,
        *,
        is_unclear_input: bool = False,
        turn_decision: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        slots_cfg = self.state.config.get("survey_slots", []) or []
        current_cfg = self._slot_definition(self.state.current_slot) or {}
        stage1_ctx = self.get_stage1_resolution_context()
        current_question = (
            stage1_ctx.get("current_question")
            or self._current_slot_question_text()
            or ""
        )
        current_response_type = (
            stage1_ctx.get("response_type")
            or current_cfg.get("response_type")
        )
        allowed = stage1_ctx.get("allowed_values")
        if not isinstance(allowed, list):
            allowed = current_cfg.get("allowed_values")
        if not isinstance(allowed, list):
            allowed = self.state.config.get("response_types", {}).get(current_response_type or "")
        answered_count = len([v for v in self.state.slots.values() if v is not None])
        lang_name = "Spanish" if (self.language or "en").startswith("es") else "English"

        latest_user = ""
        for entry in reversed(self.state.history):
            if entry.get("role") == "user":
                latest_user = (entry.get("content") or "").strip()
                break

        snapshot = {
            "channel": "text_chat",
            "reply_language": lang_name,
            "language_code": self.language,
            "consent": self.state.consent,
            "current_slot": self.state.current_slot,
            "current_question": current_question,
            "current_response_type": current_response_type,
            "current_allowed_values": allowed if isinstance(allowed, list) else None,
            "latest_participant_message": latest_user,
            "answered_count": answered_count,
            "total_slots": len(slots_cfg),
            "slots_filled": {k: v for k, v in self.state.slots.items() if v is not None},
            "branch_facts": self.state.branch_facts,
            "times_reasked_current_slot": self.state.times_reasked_current_slot,
            "pending_decline_confirmation": self.state.pending_decline_confirmation,
            "pending_unclear_continue_confirmation": self.state.pending_unclear_continue_confirmation,
            "pending_satisfaction_confirmation": self.state.pending_satisfaction_confirmation,
            "unclear_input": is_unclear_input,
            "stage1_resolution": (turn_decision or {}).get("stage1_resolution") or {},
        }

        recent_history = [
            {"role": t.get("role"), "content": t.get("content")}
            for t in self.state.history[-_MAX_HISTORY_TURNS_FOR_LLM:]
            if t.get("content")
        ]

        state_text = (
            "TEXT CHAT STATE (read-only):\n"
            + json.dumps(snapshot, ensure_ascii=False)
            + "\n\nTurn guidance:\n"
            f"- Reply in {lang_name}.\n"
            "- First interpret the latest message against the current question and the full thread.\n"
            "- Write that interpretation in intent_summary before choosing an action.\n"
            "- Meaning matters more than exact keywords. Understand slang, typos, short replies, and indirect answers.\n"
            "- A reply can do two things at once. If it answers the current question and asks something, store the answer, answer their question, and move forward.\n"
            "- Treat an implied answer as an answer when its meaning is clear. Example: 'I just turned 21' means yes to age 18+.\n"
            "- Do not guess when two meanings would produce different stored answers. Ask one short clarification instead.\n"
            "- A leading 'no, but like...' or 'no, I mean...' before a repeated question usually repairs the conversation; do not store it as a no answer unless they clearly answer the survey question.\n"
            "- Never ignore a direct question, concern, correction, or refusal just to repeat the survey question.\n"
            "- Infer the participant's tone from the actual thread.\n"
            "- Sound natural and conversational while staying honest that you are an automated survey assistant.\n"
            "- Use the thread; react to what they actually said before asking the next thing.\n"
            "- If they ask who you are or whether you are human, say plainly that you are an automated survey assistant, then return to the current question. Never claim to be human.\n"
            "- If they ask what they get, mention the gift card drawing if configured, then return to the current question.\n"
            "- Respect slots_filled. Do not ask a question that has already been answered; continue from current_slot.\n"
            "- Keep it to 1-2 short sentences with standard capitalization and punctuation.\n"
            "- Be warm and approachable, but avoid slang, forced familiarity, and filler such as 'yeah fair', 'oh nice', or 'bro'.\n"
            "- If answered_current_question is true, use an advancing action and include the parsed value.\n"
            "- When not_sure is allowed, 'I'm not sure', 'I don't know', and 'no sé' are complete answers: use action=answer and value=not_sure. Never re-ask the same scale question.\n"
            "- Use answer_user_question only when the message contains no usable answer to the current question.\n"
            "- If they answered, move on in the same bubble. For a side question, answer briefly, then ask the next survey question.\n"
            "- Never say: 'Thank you for your response', 'I appreciate your participation', 'To continue'.\n\n"
            "Current task:\n"
            f"- slot_id: {self.state.current_slot}\n"
            f"- question: {current_question}\n"
            f"- response_type: {current_response_type}\n"
            f"- allowed_values: {allowed if isinstance(allowed, list) else None}"
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "system", "content": state_text},
        ]
        for turn in recent_history:
            role = "assistant" if turn["role"] == "assistant" else "user"
            messages.append({"role": role, "content": turn["content"][:_MAX_TURN_CHARS_FOR_LLM]})
        messages.append({
            "role": "user",
            "content": (
                "Understand the latest participant text in context, respond to its meaning, "
                "and return exactly one fill_slot decision."
            ),
        })
        return messages
    # Conversational actions that keep the participant on the SAME slot
    # (no usable answer landed). Repeats of these on one slot are what we
    # escalate the wording for.
    _REASK_ESCALATION_ACTIONS = {
        "clarify",
        "repeat_question",
        "answer_user_question",
        "redirect_off_topic",
        "acknowledge_off_topic",
    }

    def _update_reask_counter(
        self, pre_action_slot: Optional[str], apply_result: Optional[dict[str, Any]]
    ) -> None:
        """Track consecutive non-advancing turns on the current slot so the
        LLM can escalate its wording instead of repeating a canned line.
        Purely structural bookkeeping (like abuse/off-topic strikes); it
        never decides what the bot says."""
        applied_action = str((apply_result or {}).get("action") or "").strip()
        if not applied_action or applied_action == "wait":
            # Thinking/no-op turns don't count against the participant.
            return
        # A rejected answer (e.g. value not in the slot's allowed set - the
        # participant said "maybe" to a yes/no question, so we tried not_sure and
        # the state guard bounced it) leaves us on the SAME slot and forces
        # another re-ask. It must count as a non-advancing turn, exactly like
        # clarify/repeat. Otherwise it resets the stuck-counter and the request
        # loops forever on one unanswerable question (the Heritage Center
        # loop). Only a genuinely applied answer means the slot moved on.
        answer_was_applied = (
            applied_action == "answer" and bool((apply_result or {}).get("applied"))
        )
        non_advancing = (
            applied_action in self._REASK_ESCALATION_ACTIONS
            or (applied_action == "answer" and not answer_was_applied)
        )
        if non_advancing:
            if self.state.reask_tracked_slot == pre_action_slot:
                self.state.times_reasked_current_slot += 1
            else:
                self.state.reask_tracked_slot = pre_action_slot
                self.state.times_reasked_current_slot = 1
        else:
            # Answered / advanced / session-control: the slot moved on.
            self.state.times_reasked_current_slot = 0
            self.state.reask_tracked_slot = self.state.current_slot

    async def _force_progress_after_stuck_slot(
        self, slot_id: Optional[str], turn_id: Optional[int]
    ) -> AsyncIterator[tuple[str, str]]:
        """Break a stuck-question loop. The participant has not produced a usable
        answer after many tries. Like a real interviewer, we stop pressing:
        on a hard screening gate we wrap up warmly; on any other survey
        question we let it go and move on so the rest of the survey still
        gets done. This is one of the few deterministic safety lines (there
        is no good LLM turn to generate here - the model has already tried
        several times), so the wording is varied to stay human."""
        self.state.times_reasked_current_slot = 0
        self.state.reask_tracked_slot = None
        screening = {"language_pick", "consent", "q1_age", "q2_zip", "q2a_boundary"}
        if slot_id in screening:
            bye = self._natural_pick(
                [
                    "No worries, it sounds like this isn't a great time. I'll let you go - take care.",
                    "That's alright, I won't keep you. Thanks for your time, take care.",
                ],
                [
                    "No se preocupe, parece que no es buen momento. Le dejo ir, que esté bien.",
                    "Está bien, no le quito más tiempo. Gracias, que tenga buen día.",
                ],
            )
            async for clause in self._emit_and_end(bye, status="incomplete"):
                yield clause
            return

        session_store.add_note(
            self.state.session_id,
            f"slot {slot_id} skipped after repeated unclear answers",
        )
        self._mark_slot_skipped(slot_id)
        self._advance_to_next_unfilled()
        if self.state.is_done:
            # Skipping the last question completed the survey.
            return
        transition = self._natural_pick(
            ["No problem, let's move on.", "That's alright, let's keep going.", "No worries, moving on."],
            ["No hay problema, sigamos.", "Está bien, continuemos.", "No se preocupe, sigamos."],
        )
        clauses = self._current_slot_prompt_clauses(include_prefix=True, reply_text="")
        if not clauses:
            yield (transition, self.language)
            return
        first_text, first_lang = clauses[0]
        yield (f"{transition} {first_text}".strip(), first_lang)
        for text, lang in clauses[1:]:
            if (text or "").strip():
                yield (text, lang)

    async def _end_session_after_repeated_questions(
        self, turn_id: Optional[int]
    ) -> AsyncIterator[tuple[str, str]]:
        """The participant has kept asking questions / deviating instead of engaging
        with the survey, past limits.max_user_question_deviations. Like a real
        interviewer, we stop pressing and let them go warmly - they clearly are
        not comfortable taking the survey right now. This is a deterministic
        safety line (the model has already answered several times and there is
        no useful turn left to generate), so the wording is varied to stay
        human."""
        self.state.consecutive_user_questions = 0
        self.state.pending_satisfaction_confirmation = False
        self.state.satisfaction_confirm_slot = None
        session_store.add_note(
            self.state.session_id,
            "wrapped up after participant kept asking questions instead of engaging",
        )
        bye = self._natural_pick(
            [
                "I get the sense this might not be the best time for the survey, "
                "and that's totally understandable - I'll let you go. Thanks so "
                "much for your time, take care.",
                "No worries at all - it sounds like you're not quite up for the "
                "survey right now, and that's completely fine. I'll let you go, "
                "take care.",
            ],
            [
                "Tengo la impresi\u00f3n de que quiz\u00e1s no es el mejor momento para "
                "la encuesta, y lo entiendo perfectamente. Le dejo seguir. "
                "Muchas gracias por su tiempo, que est\u00e9 bien.",
                "No se preocupe, parece que no es buen momento para la encuesta, "
                "y est\u00e1 totalmente bien. Le dejo ir, que tenga buen d\u00eda.",
            ],
        )
        async for clause in self._emit_and_end(bye, status="declined_mid_survey"):
            yield clause

    def _screen_out_is_justified(
        self,
        current_slot: Optional[str],
        reason: str,
        user_text: str,
    ) -> bool:
        """Deterministic backstop for the destructive screen_out action.

        The 4B model sometimes fires screen_out when the participant merely ASKS
        about a gate ("is there a reason you need my ZIP?") or hesitates -
        which must never end the session. A screen_out is only justified by a
        clear, disqualifying ANSWER to the current gate, never by a question
        or a soft "I'd rather not". Genuine out-of-area ZIPs are caught by the
        value-validation path (_screen_out_check), not by this raw action, so a
        free-form screened_out_zip is never honoured here. Required gates still
        get their criteria (consent=yes, 18+, in-area ZIP); anything that is
        not a clear disqualifying answer falls through to answer/re-ask."""
        text = (user_text or "").strip()
        if not text:
            return False
        # A question is never grounds to end the session - answer it and re-ask.
        if self._text_has_question(text):
            return False
        # A clear, non-question answer to the age/boundary gate (e.g. "no",
        # "I'm sixteen", "I live outside the district") is a real disqualifier.
        if reason in {"screened_out_age", "screened_out_boundary"}:
            return True
        # screened_out_zip must come from an actual ZIP value (value path), and
        # age_refused / soft declines should be confirmed or re-asked, never
        # turned into an instant hang-up off an ambiguous line.
        return False

    async def _apply_tool_call(
        self,
        tool_call: dict[str, Any],
        *,
        user_text: str = "",
        turn_id: Optional[int] = None,
        stage1_resolution: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        raw_name = (tool_call.get("name") or "").strip()
        args = dict(tool_call.get("arguments") or {})
        action = _tool_action_from_payload(tool_call)
        result: dict[str, Any] = {
            "applied": True,
            "reason": "ok",
            "action": action,
            "slot_id": args.get("slot_id"),
            "value": args.get("value"),
        }
        if not action:
            logger.info(
                f"[agent] ignoring unknown tool invocation name={raw_name!r} args_keys={list(args.keys())}"
            )
            result.update({"applied": False, "reason": "unknown_action"})
            return result
        if raw_name != "fill_slot" and raw_name in _TOOL_ACTIONS:
            logger.info(
                f"[agent] normalising shorthand tool invocation  name={raw_name!r} -> action={action!r}"
            )
            args["action"] = action
        slot_id = args.get("slot_id") or None
        value = args.get("value")
        next_slot = args.get("next_slot_id") or None
        s = self.state

        if action == "language_switch":
            action = "answer"
            slot_id = "language_pick"
            value = args.get("language")
        elif action == "consent_yes":
            action = "answer"
            slot_id = "consent"
            value = "yes"
        elif action == "consent_no":
            action = "answer"
            slot_id = "consent"
            value = "no"
        elif action == "answer":
            slot_id = slot_id or s.current_slot
        elif action in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE:
            # These actions (answer_user_question, clarify, repeat_question,
            # hold_start...) never write a slot value, so a stale or mismatched
            # slot_id from the model must not get them rejected by the
            # wrong-slot guard below - that would silently drop the participant's
            # question/clarification. Anchor them to the active slot.
            slot_id = s.current_slot or slot_id

        allowed_wrong_slot_actions = {
            "end_session",
            "screen_out",
            "opt_out_confirm",
            "followup_request",
            "consent_no",
        }
        if (
            slot_id
            and s.current_slot
            and slot_id != s.current_slot
            and action not in allowed_wrong_slot_actions
            and action != "answer"
        ):
            logger.warning(
                "[state_guard] rejected wrong slot_id session_id=%s turn_id=%s current_slot=%r llm_slot_id=%r action=%r",
                s.session_id,
                turn_id,
                s.current_slot,
                slot_id,
                action,
            )
            result.update(
                {
                    "applied": False,
                    "reason": "wrong_slot_id",
                    "recovery_prompt": self._current_slot_question_text(),
                }
            )
            return result

        if action == "answer" and value is not None:
            apply = await self.apply_slot_result(
                current_slot=s.current_slot,
                value=value,
                action="answer",
                reply_text=str(args.get("reply_text") or ""),
                source="stage2",
                stage1_resolution=stage1_resolution,
                stage2_tool_call=tool_call,
                user_text=user_text,
                turn_id=turn_id,
                llm_slot_id=slot_id,
                llm_next_slot_id=next_slot,
            )
            session_store.log_event(
                s.session_id,
                "parse",
                mode="stage2_apply_result",
                applied=apply.get("applied"),
                reason=apply.get("reason"),
                slot_id=apply.get("slot_id"),
                value=apply.get("value"),
                next_slot=apply.get("next_slot"),
            )
            result.update(apply)
            result["action"] = action
            result["slot_id"] = slot_id
            result["value"] = value
            return result
        if action == "answer" and value is None:
            result.update(
                {
                    "applied": False,
                    "reason": "missing_answer_value",
                    "recovery_prompt": self._current_slot_question_text(),
                }
            )
            return result
        elif action == "ask_next":
            if s.current_slot in {"language_pick", "consent", "q1_age", "q2_zip", "q2a_boundary"}:
                logger.warning(
                    "[turn_rejected] session_id=%s turn_id=%s slot=%r source=stage2 reason=%s recovery_prompt=%r",
                    s.session_id,
                    turn_id,
                    s.current_slot,
                    "required_gate_cannot_ask_next",
                    self._current_slot_question_text(),
                )
                result.update(
                    {
                        "applied": False,
                        "reason": "required_gate_cannot_ask_next",
                        "recovery_prompt": self._current_slot_question_text(),
                    }
                )
                return result
            # Do not let the model skip PAST a question we still need answered.
            # ask_next means "nothing to record here, move on"; if the current
            # slot is still empty and is one we are supposed to ask, advancing
            # would silently drop a required answer (survey data loss / flow
            # drift). Re-ask the current question instead.
            cur = s.current_slot
            if cur and s.slots.get(cur) is None:
                slot_def = self._slot_definition(cur)
                if slot_def and _slot_is_askable(slot_def, s):
                    logger.warning(
                        "[turn_rejected] session_id=%s turn_id=%s slot=%r source=stage2 "
                        "reason=ask_next_on_unfilled_slot recovery_prompt=%r",
                        s.session_id,
                        turn_id,
                        cur,
                        self._current_slot_question_text(),
                    )
                    result.update(
                        {
                            "applied": False,
                            "reason": "ask_next_on_unfilled_slot",
                            "recovery_prompt": self._current_slot_question_text(),
                        }
                    )
                    return result
            if next_slot:
                logger.warning(
                    "[state_guard] ignored llm next_slot_id session_id=%s turn_id=%s current_slot=%r llm_next_slot=%r runtime_next_slot=%r",
                    s.session_id,
                    turn_id,
                    s.current_slot,
                    next_slot,
                    self._peek_next_flow_slot_after(s.current_slot) if s.current_slot else None,
                )
            self._advance_to_next_unfilled()

        elif action == "hold_start":
            s.on_hold = True
            s.hold_started_at = time.time()
            s.hold_kind = "regular"

        elif action == "hold_resume":
            s.on_hold = False
            s.hold_started_at = None
            s.hold_kind = None

        elif action == "person_switch_start":
            if s.current_slot and s.current_slot != "q1_age" and s.consent == "yes":
                s.person_switch_locked = True
                # locked: refuse to continue with a new respondent
                result.update(
                    {
                        "applied": False,
                        "reason": "person_switch_locked",
                    }
                )
                return result
            s.on_hold = True
            s.hold_started_at = time.time()
            s.hold_kind = "person_switch"
            s.person_switch_attempted = True

        elif action == "person_switch_resume":
            s.on_hold = False
            s.hold_started_at = None
            s.hold_kind = None

        elif action == "person_switch_refuse":
            await self.force_end("person_switch")

        elif action == "abuse_warning":
            s.abuse_strikes = max(s.abuse_strikes, 1)

        elif action == "opt_out_confirm":
            await self.force_end("opt_out")

        elif action == "followup_request":
            await self.force_end("followup_requested")

        elif action == "decline_mid_survey_confirm":
            s.pending_decline_confirmation = True

        elif action == "decline_mid_survey_continue":
            s.pending_decline_confirmation = False

        elif action == "screen_out":
            reason = args.get("screen_out_reason") or "screened_out"
            current_slot = s.current_slot
            allowed_by_slot = {
                "q1_age": {"screened_out_age", "age_refused"},
                "q2_zip": {"screened_out_zip"},
                "q2a_boundary": {"screened_out_boundary"},
            }
            allowed_reasons = allowed_by_slot.get(current_slot or "", set())
            justified = self._screen_out_is_justified(
                current_slot, reason, user_text
            )
            if reason not in allowed_reasons or not justified:
                reject_reason = (
                    "invalid_screen_out_reason"
                    if reason not in allowed_reasons
                    else "screen_out_not_justified"
                )
                logger.warning(
                    "[agent] rejected screen_out action  session_id=%s current_slot=%r reason=%r why=%s user_text=%r",
                    s.session_id,
                    current_slot,
                    reason,
                    reject_reason,
                    user_text,
                )
                current_q = self._current_slot_question_text()
                # The participant did NOT disqualify themselves - they asked a
                # question or hesitated. Never hang up here. If they asked a
                # question, answer it first, then re-ask the same gate so the
                # session continues exactly like a human interviewer would.
                inline = ""
                if user_text and self._text_has_question(user_text):
                    try:
                        inline = await self._compose_inline_answer(user_text)
                    except Exception:  # noqa: BLE001
                        inline = ""
                reask = ""
                if current_q:
                    reask = await self._compose_recovery_via_llm(
                        action="clarify",
                        pre_action_slot=current_slot,
                        pre_action_question=current_q,
                        user_text=user_text,
                    )
                recovery = ""
                if inline and reask:
                    recovery = await self._compose_participant_line_via_llm(
                        task=f"One bubble: {inline!r} then {reask!r}",
                        retries=2,
                    ) or f"{inline} {reask}".strip()
                elif inline:
                    recovery = inline
                else:
                    recovery = reask
                if recovery:
                    self._pending_recovery_text = recovery
                session_store.log_event(
                    s.session_id,
                    "parse",
                    mode="screen_out_rejected",
                    current_slot=current_slot,
                    attempted_reason=reason,
                    reject_reason=reject_reason,
                    user_text=user_text,
                )
                result.update(
                    {
                        "applied": False,
                        "reason": reject_reason,
                        "recovery_prompt": self._current_slot_question_text(),
                    }
                )
                return result
            await self.force_end(reason)

        elif action == "end_session":
            status = args.get("end_status") or "completed"
            await self.force_end(status)

        elif action in {"clarify", "repeat_question", "acknowledge_off_topic", "answer_user_question"}:
            # answer_user_question: we just answered the participant's in-scope
            # question. Instead of re-asking the survey question, we ask a
            # brief "okay to keep going?" confirmation and WAIT, so the
            # participant's next reply is interpreted as their continue/ask-again/
            # stop decision (see HANDLING A PARTICIPANT'S QUESTION). Scope this to
            # the actual survey (consent given, not on the screening gates) so
            # language/consent keep their own retry handling.
            if (
                action == "answer_user_question"
                and s.consent == "yes"
                and s.current_slot not in {"language_pick", "consent"}
            ):
                s.pending_satisfaction_confirmation = True
                s.satisfaction_confirm_slot = s.current_slot
            # reply response only - no slot state change

        elif action == "wait":
            # Participant is thinking / pausing mid-utterance. The agent
            # stays silent. We deliberately do NOT reset dead-air pokes
            # here - if the participant goes fully silent for the dead-air
            # window, the existing watchdog will check on them. The
            # next input parser final will reset it normally.
            pass

        elif action == "redirect_off_topic":
            s.off_topic_strikes += 1
            if s.off_topic_strikes >= int(self.limits.get("max_off_topic_attempts", 3)):
                await self.force_end("off_topic_ended")
        result.update({"action": action, "slot_id": slot_id, "value": value})
        return result

    def _set_current_slot(self, slot_id: str) -> None:
        slot = self._slot_definition(slot_id)
        if slot is None:
            return
        if slot_id not in {"language_pick", "consent"} and not _slot_is_askable(slot, self.state):
            self._advance_to_next_unfilled()
            return
        self.state.current_slot = slot_id
        text = (
            slot.get(f"question_text_{self.language}") or slot.get("question_text_en") or ""
        )
        session_store.record_question(self.state.session_id, slot_id, text)

    def _advance_to_next_unfilled(self) -> None:
        if self.state.current_slot == "language_pick":
            self._set_current_slot("consent")
            return
        if self.state.current_slot == "consent":
            for slot in self.state.config.get("survey_slots", []):
                sid = slot["id"]
                if self.state.slots.get(sid) is not None:
                    continue
                if not _slot_is_askable(slot, self.state):
                    continue
                self._set_current_slot(sid)
                return
            self.state.is_done = True
            self.state.final_status = "completed"
            session_store.finish_session(self.state.session_id, status="completed")
            return
        slots = self.state.config.get("survey_slots", [])
        current_index = next(
            (
                index
                for index, slot in enumerate(slots)
                if slot.get("id") == self.state.current_slot
            ),
            -1,
        )
        for slot in slots[current_index + 1 :]:
            sid = slot["id"]
            if self.state.slots.get(sid) is not None:
                continue
            if not _slot_is_askable(slot, self.state):
                continue
            self.state.current_slot = sid
            text = (
                slot.get(f"question_text_{self.language}")
                or slot.get("question_text_en")
                or ""
            )
            session_store.record_question(self.state.session_id, sid, text)
            return
        # No slots left -> survey complete
        self.state.is_done = True
        self.state.final_status = "completed"
        session_store.finish_session(self.state.session_id, status="completed")

    async def _emit_and_end(self, text: str, status: str) -> AsyncIterator[tuple[str, str]]:
        self.state.append_assistant(text)
        session_store.log_turn(self.state.session_id, "assistant", text, intent=status)
        yield (text, self.language)
        await self.force_end(status)

    async def unclear_reprompt(self) -> AsyncIterator[tuple[str, str]]:
        for text, lang in self._unclear_reprompt_clauses():
            if not text:
                continue
            self.state.append_assistant(text)
            session_store.log_turn(self.state.session_id, "assistant", text, intent="unclear_reprompt")
            yield (text, lang)

    def _unclear_continue_prompt(self) -> str:
        """Fallback when repeated text messages are empty or unclear."""
        return self._natural_pick(
            [
                "Sorry, that still isn't coming through clearly. Want to keep going?",
                "I’m still not quite getting that. Should we continue?",
                "That came through unclear again. Do you want to keep going?",
            ],
            [
                "Perdón, todavía no me queda claro. ¿Quiere seguir?",
                "Aún no lo estoy entendiendo bien. ¿Seguimos?",
                "Eso volvió a llegar poco claro. ¿Quiere continuar?",
            ],
        )

    def _unclear_check_system_prompt(
        self, lang: str, *, escalate: bool, current_question: str
    ) -> str:
        """Small tool-free prompt to author an unclear-message check-in for text chat."""
        name = (
            self.persona.get("name")
            or self.persona.get("name_female")
            or self.persona.get("name_male")
            or "Sam"
        )
        org = (
            self.persona.get("organization")
            or self.persona.get("organization_short")
            or ("the District" if lang != "es" else "el Distrito")
        )
        q = (current_question or "").strip()
        if lang == "es":
            ask_q = (
                f"Luego vuelve a hacer, con tus propias palabras, la pregunta actual: \"{q}\""
                if q
                else "Si hay una pregunta pendiente, vuelve a hacerla con tus propias palabras."
            )
            extra = (
                " Como ya pasó varias veces, pregunta también con calma si prefiere continuar o si es mal momento."
                if escalate
                else ""
            )
            return (
                f"Eres {name}, asistente de encuesta por chat de {org}. "
                "El participante envió un mensaje vacío o difícil de interpretar. "
                "En una o dos frases cortas, pídele amablemente que aclare o lo intente de nuevo. "
                + ask_q + "." + extra +
                " No menciones detalles técnicos ni te presentes de nuevo. Devuelve solo el texto del chat."
            )
        ask_q = (
            f"Then re-ask the current question in your own words: \"{q}\""
            if q
            else "If a question is pending, re-ask it in your own words."
        )
        extra = (
            " Since this has happened a few times, also gently ask whether they want to continue or if now is a bad time."
            if escalate
            else ""
        )
        return (
            f"You are {name}, a text-chat survey assistant for {org}. "
            "The participant sent an empty or hard-to-interpret message. "
            "In one or two short chat sentences, kindly ask them to clarify or try again. "
            + ask_q + "." + extra +
            " Do not mention technical details or re-introduce yourself. Reply with chat text only, no JSON."
        )

    async def _compose_unclear_check_line(self, *, escalate: bool) -> str:
        """LLM-author a short unclear-message check-in for text chat."""
        lang = (self.language or "en").strip().lower()
        if self._llm_budget_exhausted(2.0):
            logger.info(
                "[agent] skipping unclear-check compose - per-turn LLM budget "
                "spent session_id=%s",
                self.state.session_id,
            )
            return ""
        system_prompt = self._unclear_check_system_prompt(
            lang, escalate=escalate, current_question=self._current_slot_question()
        )
        try:
            result = await asyncio.wait_for(
                self.llm.chat_blocking(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": "[the participant's message was empty or unclear]"},
                    ],
                    max_tokens=90,
                    temperature=0.7,
                    disable_thinking=True,
                ),
                timeout=max(1.0, self._llm_time_left()),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[agent] unclear-check compose failed session_id=%s error=%s",
                self.state.session_id,
                exc,
            )
            return ""
        raw = self._strip_think((result or {}).get("text") or "").strip()
        if not raw:
            return ""
        if raw[:1] in "[{" or "fill_slot" in raw or '"action"' in raw:
            salvaged = self._extract_reply_from_json(raw)
            if not salvaged:
                return ""
            raw = salvaged
        return self._participant_facing_text(
            self._strip_help_desk_offers(raw).strip().strip('"').strip()
        )

    async def _handle_unclear_input(self) -> AsyncIterator[tuple[str, str]]:
        """Handle a text message that arrived but was empty or unusable."""
        self.state.unclear_message_streak += 1
        streak = self.state.unclear_message_streak
        session_store.log_event(
            self.state.session_id,
            "parse",
            mode="unclear_input",
            slot=self.state.current_slot,
            unclear_message_streak=streak,
        )
        logger.info(
            "[agent] unclear input  session_id=%s  streak=%s  slot=%r",
            self.state.session_id,
            streak,
            self.state.current_slot,
        )
        if streak >= 2:
            self.state.pending_unclear_continue_confirmation = True
        line = await self._compose_unclear_check_line(escalate=streak >= 2)
        if not line:
            line = await self._compose_participant_line_via_llm(
                task=(
                    "The participant sent an empty or unclear text message. "
                    "Ask them briefly to clarify or try again."
                    + (
                        " Gently ask if they want to continue or if now is a bad time."
                        if streak >= 2
                        else ""
                    )
                ),
                retries=3,
            )
        if not line:
            return
        self.state.append_assistant(line)
        session_store.log_turn(self.state.session_id, "assistant", line, intent="unclear_input_check_in")
        session_store.log_event(
            self.state.session_id,
            "parse",
            mode="unclear_input_check_in",
            slot=self.state.current_slot,
        )
        yield (line, self.language)

    async def _emit_slot_followup_if_needed(
        self,
        *,
        tool_call: Optional[dict[str, Any]],
        reply_text: str,
        pre_action_slot: Optional[str] = None,
        pre_action_question: str = "",
        pre_action_language: Optional[str] = None,
        emitted_anything: bool = False,
        apply_result: Optional[dict[str, Any]] = None,
        lead_in: str = "",
    ) -> AsyncIterator[tuple[str, str]]:
        if self._pending_recovery_text:
            recover = self._pending_recovery_text
            self._pending_recovery_text = None
            self.state.append_assistant(recover)
            session_store.log_turn(
                self.state.session_id,
                "assistant",
                recover,
                intent="screen_out_recovery_reask",
            )
            yield (recover, self.language)
            return
        if self.state.is_done or self.state.on_hold:
            if lead_in:
                self.state.append_assistant(self._participant_facing_text(lead_in))
                session_store.log_turn(
                    self.state.session_id, "assistant", lead_in, intent="slot_followup"
                )
                yield (lead_in, self.language)
            return
        if not tool_call:
            return
        action = _tool_action_from_payload(tool_call) or ""
        applied_action = str((apply_result or {}).get("action") or action or "").strip()
        # Conversational actions that stay on the SAME slot (clarify,
        # repeat_question, answer_user_question, redirect_off_topic,
        # acknowledge_off_topic, plus hold/opt-out/follow-up/etc.) are owned by
        # the LLM: its reply_text is the COMPLETE natural turn,
        # including bringing the participant back to the current question in its
        # own words. The runtime must NOT staple the verbatim configured
        # question on top of that - doing so produced the robotic
        # double-question ("Just to confirm, did you say 611?" immediately
        # followed by "What is the ZIP code of your home address?").
        #
        # We only fall through to a deterministic re-ask as a SILENCE GUARD:
        # when the model answered/acknowledged but did not actually pose a
        # question, so the survey would otherwise stall. If the model's
        # reply already contains a question, we trust it and stay quiet.
        if (
            applied_action in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE
            and (emitted_anything or (reply_text or "").strip())
        ):
            if applied_action not in SurveyAgent._REASK_AFTER_CONVERSATIONAL:
                return
            # IMPORTANT: check the BOT's own reply with a STRICT punctuation
            # test, not _text_has_question. _text_has_question falls back to
            # wh-words ("what/why/how/...") because the input layer drops the trailing
            # '?' on PARTICIPANT transcripts - but the bot's own text output text is always
            # well punctuated, and its answers routinely contain those words as
            # ordinary prose ("...to better understand HOW we can serve you",
            # "this is WHAT the District does"). Using the loose check here made
            # the guard think the bot had already re-asked, so it stayed silent
            # and the participant was left with nothing to answer until the dead-air
            # poke. A real re-ask from the bot
            # always ends in '?'/'¿', so require that.
            if "?" in (reply_text or "") or "\u00bf" in (reply_text or ""):
                return
            # else: the LLM spoke but never returned to a question - fall
            # through and append a brief re-ask so the participant is not left
            # without a prompt.
        first = True
        emitted_any = False
        for hint_text, lang in self._slot_followup_clauses(
            tool_call=tool_call,
            reply_text=reply_text,
            pre_action_slot=pre_action_slot,
            pre_action_question=pre_action_question,
            pre_action_language=pre_action_language,
            apply_result=apply_result,
        ):
            out_text = await self._llm_followup_from_hint(
                hint=hint_text,
                slot_id=str((apply_result or {}).get("next_slot") or "").strip()
                or self.state.current_slot
                or pre_action_slot,
                lead_in=lead_in if first else "",
            )
            if not out_text:
                continue
            first = False
            emitted_any = True
            self.state.append_assistant(out_text)
            session_store.log_turn(
                self.state.session_id, "assistant", out_text, intent="slot_followup"
            )
            yield (out_text, lang)
        if lead_in and not emitted_any:
            # No follow-up question was produced (already present, or nothing
            # left to ask) - still emit the acknowledgement so it is never
            # dropped.
            self.state.append_assistant(self._participant_facing_text(lead_in))
            session_store.log_turn(
                self.state.session_id, "assistant", lead_in, intent="slot_followup"
            )
            yield (lead_in, self.language)

    def _slot_followup_clauses(
        self,
        *,
        tool_call: Optional[dict[str, Any]],
        reply_text: str,
        pre_action_slot: Optional[str] = None,
        pre_action_question: str = "",
        pre_action_language: Optional[str] = None,
        apply_result: Optional[dict[str, Any]] = None,
    ) -> list[tuple[str, str]]:
        if not tool_call or self.state.is_done:
            return []
        args = tool_call.get("arguments") or {}
        action = _tool_action_from_payload(tool_call)
        reply = reply_text or ""
        applied_action = str((apply_result or {}).get("action") or action or "").strip()
        apply_succeeded = bool((apply_result or {}).get("applied"))
        runtime_next_slot = str((apply_result or {}).get("next_slot") or "").strip() or None
        runtime_next_question = str((apply_result or {}).get("next_question") or "").strip()

        if not action:
            return []

        # For accepted answer actions, runtime next_slot/next_question are the
        # source of truth. If we advanced, always ensure the required runtime
        # prompt is reply unless it is already present in reply text.
        if applied_action == "answer" and apply_succeeded and runtime_next_slot:
            if SurveyAgent._bot_text_includes_question(reply):
                return []
            if pre_action_slot == "language_pick" and runtime_next_slot == "consent":
                if runtime_next_question and not _contains_verbatim_question(reply, runtime_next_question):
                    return [(runtime_next_question, self.language)]
                return []
            clauses = self._current_slot_prompt_clauses(
                include_prefix=True,
                reply_text=reply,
            )
            if clauses:
                return clauses
            if runtime_next_question and not _contains_verbatim_question(reply, runtime_next_question):
                brief = self._brief_reask_for_slot(runtime_next_slot, runtime_next_question)
                return [(brief or runtime_next_question, self.language)]
            return []

        # For language_switch we transition into consent; current_slot is
        # now "consent", but the pre-action slot was "language_pick".
        if action == "language_switch":
            consent_text = self._consent_prompt(self.language)
            consent_q = self._consent_question(self.language)
            if consent_text and not _contains_verbatim_question(reply, consent_q):
                # If we just switched language and the LLM gave no
                # participant-facing text, add a natural affirmation drawn from
                # the warm rotation pool (never a flat "Got it.").
                aff = self._vary_move_forward_ack(
                    "Okay." if self.language == "en" else "Bien.", self.language
                )
                return [(f"{aff} {consent_text}".strip(), self.language)]
            return []

        # Just-applied `answer` for language_pick: state.current_slot is
        # now "consent" but pre_action_slot was "language_pick". Need to
        # emit a brief affirmation + the consent prompt in selected lang.
        if (
            action == "answer"
            and pre_action_slot == "language_pick"
            and self.state.current_slot == "consent"
        ):
            consent_text = self._consent_prompt(self.language)
            if not consent_text:
                return []
            if _contains_verbatim_question(reply, self._consent_question(self.language)):
                return []
            aff = self._vary_move_forward_ack(
                "Okay." if self.language == "en" else "Bien.", self.language
            )
            return [(f"{aff} {consent_text}".strip(), self.language)]

        # Just-applied `answer` for consent=yes: emit affirmation + first survey question.
        if (
            action == "answer"
            and pre_action_slot == "consent"
            and self.state.consent == "yes"
        ):
            clauses = self._current_slot_prompt_clauses(
                include_prefix=True, reply_text=reply
            )
            if clauses:
                transition = self._transition_prefix("consent_yes")
                first_text, first_lang = clauses[0]
                head = f"{transition} {first_text}".strip()
                return [(head, first_lang)] + clauses[1:]
            return []

        if action not in _SLOT_REASK_ACTIONS:
            return []

        # Conversational actions (clarify / repeat_question /
        # answer_user_question / redirect_off_topic) stay on the ACTIVE
        # slot. Prefer the pre-action question text if available so we
        # do not lose context when the LLM made the action while the
        # slot itself did not move.
        active_slot = pre_action_slot or self.state.current_slot
        active_question = (pre_action_question or "").strip()

        if active_slot == "language_pick":
            lang_prompt = active_question or self._language_pick_prompt(self.language)
            if not lang_prompt:
                return []
            if _contains_verbatim_question(reply, lang_prompt) or self._reply_already_asks_language(reply):
                return []
            # If the model already spoke (e.g. answered a question), append
            # only a SHORT return to the language question - never echo the
            # answer back. Otherwise compose the full fallback line.
            if (reply or "").strip():
                return [(self._brief_reask_for_slot("language_pick", lang_prompt), self.language)]
            return [
                (
                    self._compose_followup(reply, lang_prompt, action, active_slot="language_pick"),
                    self.language,
                )
            ]

        if active_slot == "consent":
            consent_q = self._consent_question(self.language)
            if not consent_q:
                return []
            if _contains_verbatim_question(reply, consent_q) or self._reply_already_asks_consent(reply):
                return []
            if (reply or "").strip():
                return [(self._brief_reask_for_slot("consent", consent_q), self.language)]
            return [
                (
                    self._compose_followup(reply, consent_q, action, active_slot="consent"),
                    self.language,
                )
            ]

        if self.state.consent != "yes":
            return []

        # We just ANSWERED a participant's in-scope question. Do NOT re-ask the
        # survey question here - that is the behaviour we are replacing. Instead
        # ask a brief "okay to keep going?" confirmation and wait; once the
        # participant confirms (next turn -> repeat_question) the runtime returns to
        # the actual survey question. The LLM normally composes the confirm
        # itself; this is the silence-guard for when it spoke but asked nothing.
        # If the model ALREADY closed with its own hand-back question (which the
        # trim now preserves), do NOT staple a second check-in - that double
        # question ("...does that sound good? Okay to keep going?") is exactly
        # the robotic repetition we are removing.
        if action == "answer_user_question" and (reply or "").strip():
            if self._reply_ends_with_question(reply):
                return []
            return [(self._continue_confirm_line(), self.language)]

        # Other conversational actions (clarify / repeat_question /
        # redirect_off_topic / acknowledge_off_topic) on a normal survey slot
        # where the model ALREADY spoke. Append only a short, natural return to
        # the question rather than stapling the full configured prompt verbatim
        # - replaying "What is the ZIP code of your home address?" word-for-word
        # right after an answer is the robotic transition the participant noticed.
        # The model is told to flow back itself; this is just the silence-guard
        # when it didn't.
        if (
            action not in _SLOT_ADVANCE_ACTIONS
            and (reply or "").strip()
            and active_question
            and not _contains_verbatim_question(reply, active_question)
        ):
            # If the model already handed the turn back (its own re-ask question,
            # OR an imperative invitation like a "what comes to mind" nudge on an
            # open question), don't staple a second re-ask on top - one hand-back
            # per turn. Using _reply_invites_answer (not just ends_with_question)
            # is what stops a clarify nudge from being followed by the full slot
            # question verbatim - the slot-repetition participants flagged.
            if self._reply_invites_answer(reply):
                return []
            reask = self._brief_reask_for_slot(active_slot, active_question)
            if reask:
                return [(reask, self.language)]
            return []

        include_prefix = action in _SLOT_ADVANCE_ACTIONS
        return self._current_slot_prompt_clauses(
            include_prefix=include_prefix, reply_text=reply
        )

    def _compose_followup(
        self,
        reply: str,
        question: str,
        action: str,
        *,
        active_slot: Optional[str] = None,
    ) -> str:
        reply_clean = (reply or "").strip()
        if reply_clean:
            return reply_clean
        current_slot = active_slot or self.state.current_slot
        conversational_actions = {"clarify", "answer_user_question", "repeat_question"}
        if action in conversational_actions and current_slot == "language_pick":
            org = self.persona.get("organization") or "the District"
            details_en = (
                self.persona.get("what_the_district_does_short_en")
                or f"The {org} operates the Veterans Memorial Building and Heritage Center, "
                   "hosts community events, honors veterans, and supports local programs."
            )
            details_es = (
                self.persona.get("what_the_district_does_short_es")
                or f"El {org} opera el Edificio Conmemorativo de Veteranos y el Centro del Patrimonio, "
                   "realiza eventos comunitarios, honra a los veteranos y apoya programas locales."
            )
            if self.language == "es":
                return f"Esta es una breve encuesta comunitaria. {details_es} {(question or '').strip()}".strip()
            return f"This is a short community survey for {org}. {details_en} {(question or '').strip()}".strip()
        if action in conversational_actions and current_slot == "consent":
            consent_q = self._consent_question(self.language).strip() or (question or "").strip()
            if self.language == "es":
                expl = (
                    "Esta es una breve encuesta comunitaria. "
                    "Sus respuestas son anonimas y se usan solo para el analisis de la encuesta."
                )
            else:
                expl = (
                    "This is a short community survey. "
                    "Your responses are anonymous and used only for survey analysis."
                )
            return f"{expl} {consent_q}".strip()
        return (question or "").strip()

    def _unclear_reprompt_clauses(self) -> list[tuple[str, str]]:
        if self.state.current_slot == "language_pick":
            en_lead = random.choice(["Sorry,", "Apologies,", "Sorry about that,"])
            es_lead = random.choice(["Disculpe,", "Perdón,", "Disculpe,"])
            return [
                (f"{en_lead} would you prefer English or Spanish?", "en"),
                (f"{es_lead} ¿prefiere inglés o español?", "es"),
            ]

        if self.state.current_slot == "consent":
            consent_q = self._consent_question(self.language)
            if consent_q:
                prefix = self._transition_prefix("unclear")
                return [(f"{prefix} {consent_q}".strip(), self.language)]

        question = self._current_slot_question()
        if question:
            prefix = self._transition_prefix("unclear")
            return [(f"{prefix} {question}".strip(), self.language)]

        return [(
            self._natural_pick(
                [
                    "Sorry, could you say that again?",
                    "Apologies, would you mind repeating that?",
                    "Sorry, I missed that. One more time?",
                ],
                [
                    "Disculpe, ¿podría repetirlo?",
                    "Perdón, ¿lo dice una vez más?",
                    "Disculpe, no lo escuché, ¿me lo repite?",
                ],
            ),
            self.language,
        )]

    def _current_slot_question(self) -> str:
        slot_id = self.state.current_slot
        if not slot_id:
            return ""
        slot = self._slot_definition(slot_id)
        if not slot:
            return ""
        return (slot.get(f"question_text_{self.language}") or slot.get("question_text_en") or "").strip()

    def _consume_current_slot_prefix(self) -> str:
        """Return the slot's one-time prefix_text (e.g. the Path-B context
        paragraph) and mark it as played so we don't repeat it on
        re-asks/clarifications. Returns "" if there's no prefix or it
        was already reply for this slot."""
        slot_id = self.state.current_slot
        if not slot_id:
            return ""
        if slot_id in {"language_pick", "consent"}:
            return ""
        if slot_id in self.state.prefix_played:
            return ""
        slot = _slot_by_id(self.state.config, slot_id)
        if not slot:
            return ""
        prefix = (
            slot.get(f"prefix_text_{self.language}")
            or slot.get("prefix_text_en")
            or ""
        ).strip()
        if not prefix:
            return ""
        self.state.prefix_played.add(slot_id)
        return prefix

    def _current_slot_prompt_clauses(
        self, *, include_prefix: bool, reply_text: str = ""
    ) -> list[tuple[str, str]]:
        """Build the (text, lang) clauses for transitioning into the
        current slot. Returns the prefix paragraph (once per slot) +
        the question, omitting whichever the LLM has already shown
        verbatim."""
        question = self._current_slot_question()
        if not question:
            return []
        prefix = self._consume_current_slot_prefix() if include_prefix else ""
        clauses: list[tuple[str, str]] = []
        if prefix and not _contains_verbatim_question(reply_text, prefix):
            clauses.append((prefix, self.language))
        if not _contains_verbatim_question(reply_text, question):
            casual = self._brief_reask_for_slot(self.state.current_slot, question)
            clauses.append((casual or question, self.language))
        return clauses

    def _consent_question(self, language: Optional[str] = None) -> str:
        lang = (language or self.language or "en").strip().lower()
        return (
            self.verbatim.get(f"consent_question_{lang}")
            or self.verbatim.get("consent_question_en")
            or "Before we begin, this survey is anonymous and used only for survey analysis. "
               "Your responses are anonymous. Are you willing to participate?"
        ).strip()

    def _consent_intro(self, language: Optional[str] = None) -> str:
        lang = (language or self.language or "en").strip().lower()
        org = self.persona.get("organization") or self.persona.get("organization_short") or ""
        template = (
            self.verbatim.get(f"consent_intro_{lang}")
            or self.verbatim.get("consent_intro_en")
            or ""
        ).strip()
        if not template:
            return ""
        try:
            return template.format(organization=org).strip()
        except (KeyError, IndexError, ValueError):
            return template.replace("{organization}", org).strip()

    def _consent_prompt(self, language: Optional[str] = None) -> str:
        return f"{self._consent_intro(language)} {self._consent_question(language)}".strip()

    def _transition_prefix(self, action: str) -> str:
        """Short, varied bridge phrase for runtime-generated reprompts only
        (used when no live LLM turn produced the words)."""
        if action == "consent_yes":
            return self._natural_pick(
                ["nice!", "cool", "awesome", "great"],
                ["genial", "perfecto", "vale", "muy bien"],
            )
        if action == "unclear":
            return self._natural_pick(
                ["Sorry about that.", "No problem.", "Okay."],
                ["Disculpe.", "No hay problema.", "Bien."],
            )
        return ""

    async def _emit_recovery_prompt(
        self,
        *,
        intent: str,
        prefer_state_prompt: bool = False,
    ) -> AsyncIterator[tuple[str, str]]:
        for hint_text, lang in self._recovery_clauses(prefer_state_prompt=prefer_state_prompt):
            if not hint_text:
                continue
            text = await self._compose_participant_line_via_llm(
                task=f"Write a brief recovery chat line. Meaning: {hint_text!r}",
                retries=3,
            )
            if not text:
                text = hint_text
            self.state.append_assistant(text)
            session_store.log_turn(self.state.session_id, "assistant", text, intent=intent)
            yield (text, lang)

    def _recovery_clauses(self, *, prefer_state_prompt: bool = False) -> list[tuple[str, str]]:
        if prefer_state_prompt:
            # When we know where we are in the flow, prefer a deterministic
            # re-prompt of the expected next step over a generic error line.
            if self.state.current_slot == "language_pick":
                # Language is still unknown here, so we intentionally prompt in
                # BOTH languages (matches the bilingual opener) - this is not a
                # double-ask. Keep it short and human; long apologetic prefixes
                # sound robotic on a 3-second turn.
                return [
                    ("Sorry, would you prefer English or Spanish?", "en"),
                    ("Disculpe, ¿prefiere inglés o español?", "es"),
                ]
            if self.state.current_slot == "consent":
                consent_q = self._consent_question(self.language)
                if consent_q:
                    return [(consent_q, self.language)]
            if self.state.current_slot:
                slot = self._slot_definition(self.state.current_slot)
                if slot:
                    q = slot.get(f"question_text_{self.language}") or slot.get("question_text_en") or ""
                    if q:
                        prefix = self._transition_prefix("unclear")
                        return [(f"{prefix} {q}".strip(), self.language)]

        return [(
            self._natural_pick(
                [
                    "Sorry, could you say that once more?",
                    "Apologies, would you mind repeating that?",
                    "Sorry about that, could you repeat it for me?",
                ],
                [
                    "Disculpe, ¿podría repetir eso?",
                    "Perdón, ¿lo puede decir una vez más?",
                    "Disculpe, ¿me lo repite, por favor?",
                ],
            ),
            self.language,
        )]


# ---------------------------------------------------------------------------
# Helpers — branch logic, screen-out, value normalisation, prompt builder,
# clause splitter
# ---------------------------------------------------------------------------


def _slot_by_id(config: dict, slot_id: str) -> Optional[dict]:
    for s in config.get("survey_slots", []):
        if s.get("id") == slot_id:
            return s
    return None


def _slot_is_askable(slot: dict, state: SurveyState) -> bool:
    cond = slot.get("ask_only_if")
    if not cond:
        return True
    cond = cond.strip()
    # Handcrafted micro-DSL: only the patterns used by survey_config.json
    if cond == "q3_familiar_with_district == yes":
        return state.slots.get("q3_familiar_with_district") == "yes"
    if cond == "q3_familiar_with_district in [no, not_sure]":
        return state.slots.get("q3_familiar_with_district") in ("no", "not_sure")
    if cond == "q2_zip in valid_zips_boundary_check":
        return state.branch_facts.get("q2_zip_needs_boundary") is True
    return True


def _screen_out_check(config: dict, slot_id: str, value: Any, state: SurveyState) -> Optional[str]:
    slot = _slot_by_id(config, slot_id)
    if not slot:
        return None

    if slot_id == "q2_zip" and isinstance(value, str):
        zip_val = value.strip()
        if zip_val in {"unknown", "not_sure", "dont_know", "do_not_know"}:
            state.branch_facts["q2_zip_needs_boundary"] = True
            return None
        if not re.fullmatch(r"\d{5}", zip_val):
            return None
        cont = set(slot.get("valid_zips_continue") or [])
        boundary = set(slot.get("valid_zips_boundary_check") or [])
        if zip_val in cont:
            state.branch_facts["q2_zip_needs_boundary"] = False
            return None
        if zip_val in boundary:
            state.branch_facts["q2_zip_needs_boundary"] = True
            return None
        return "screened_out_zip"

    rule = slot.get("screen_out_on")
    if not rule:
        return None
    if rule.get("value") == value:
        return rule.get("reason") or "screened_out"
    return None


def _normalise_value(value: Any) -> Any:
    """LLM may emit "yes" / "Yes" / "YES" / True / etc. Normalise to lower-snake."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        v = value.strip().lower()
        return v.replace(" ", "_") if " " in v and not v.replace(" ", "").isdigit() else v
    return value


def _tool_action_from_payload(tool_call: Optional[dict[str, Any]]) -> str:
    if not tool_call:
        return ""
    name = (tool_call.get("name") or "").strip()
    args = tool_call.get("arguments") or {}
    action = str(args.get("action") or "").strip()
    if action:
        return action
    if name in _TOOL_ACTIONS:
        return name
    return ""


_PY_EXPR_FILL_SLOT_RE = re.compile(
    r"""(?xs)
    (?:<tool_call>\s*)?
    fill_slot\s*\(\s*
        (?P<body>[^)]*)
    \)
    (?:\s*</tool_call>)?
    """,
)


def _extract_python_expr_tool_decision(text: str) -> tuple[Optional[dict[str, Any]], str]:
    """Recover a fill_slot tool invocation from Python-expression-shaped content.

    Some local models emit ``fill_slot(action="wait", slot_id="x",
    value=null, reply_text=null)`` as plain content instead of a
    structured tool invocation. We parse simple ``key=value`` pairs (string,
    null, true, false, integer) and return the equivalent
    ``{"name": "fill_slot", "arguments": {...}}`` plus the text with
    the request expression removed so it never reaches text output.
    """
    if not text or "fill_slot" not in text:
        return None, text
    m = _PY_EXPR_FILL_SLOT_RE.search(text)
    if not m:
        return None, text
    body = m.group("body") or ""
    args: dict[str, Any] = {}
    # Pair matcher: key = (string|null|true|false|number). We allow
    # both single- and double-quoted strings and tolerate trailing
    # commas and whitespace.
    pair_re = re.compile(
        r"""(?xs)
        (?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*
        (?:
            "(?P<dq>(?:\\.|[^"\\])*)"
          | '(?P<sq>(?:\\.|[^'\\])*)'
          | (?P<lit>null|true|false|-?\d+(?:\.\d+)?)
        )
        """,
    )
    for pm in pair_re.finditer(body):
        k = pm.group("key")
        if pm.group("dq") is not None:
            args[k] = pm.group("dq")
        elif pm.group("sq") is not None:
            args[k] = pm.group("sq")
        else:
            lit = pm.group("lit")
            if lit == "null":
                args[k] = None
            elif lit == "true":
                args[k] = True
            elif lit == "false":
                args[k] = False
            else:
                try:
                    args[k] = int(lit) if "." not in lit else float(lit)
                except ValueError:
                    args[k] = lit
    if not args:
        return None, text
    cleaned = (text[: m.start()] + text[m.end() :]).strip()
    return {"name": "fill_slot", "arguments": args}, cleaned


def _extract_bare_args_tool_call(text: str) -> tuple[Optional[dict[str, Any]], str]:
    """Recover a fill_slot tool invocation from a bare-args JSON object.

    Some local models drop the ``{"name": "fill_slot", "arguments":
    {...}}`` wrapper and emit just the inner arguments as content,
    e.g. ``{"action": "answer", "slot_id": "q1_age", "value": "yes",
    "next_slot_id": "q2_zip"}``. ``_extract_tool_call_from_text``
    short-circuits on the absence of a "fill_slot" substring, so we
    need a separate scanner that brace-balances any top-level ``{``,
    JSON-parses it, and accepts the result if it looks like a
    fill_slot argument payload (has a string "action" key).
    """
    if not text:
        return None, text
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch != "{":
            i += 1
            continue
        # Brace-balance forward, respecting strings and escapes.
        depth = 0
        end = -1
        in_string = False
        escape = False
        for j in range(i, n):
            cj = text[j]
            if escape:
                escape = False
                continue
            if cj == "\\":
                escape = True
                continue
            if cj == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if cj == "{":
                depth += 1
            elif cj == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end < 0:
            return None, text
        raw = text[i:end]
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            i = end
            continue
        if not isinstance(payload, dict):
            i = end
            continue
        action_val = payload.get("action")
        if (
            isinstance(action_val, str)
            and action_val.strip()
            and (
                "slot_id" in payload
                or "value" in payload
                or "reply_text" in payload
                or "next_slot_id" in payload
            )
        ):
            cleaned = (text[:i] + text[end:]).strip()
            return (
                {"name": "fill_slot", "arguments": dict(payload)},
                cleaned,
            )
        i = end
    return None, text


def _extract_tool_call_from_text(text: str) -> tuple[Optional[dict[str, Any]], str]:
    """Try to recover a fill_slot tool invocation from LLM text.

    Some local models (especially when the hermes tool-invocation parser misses
    a tag) emit the JSON inline as reply text. We scan for ``fill_slot``
    occurrences, walk backwards to the enclosing ``{``, brace-balance
    forward to the matching ``}``, JSON-parse, and return both the
    parsed payload and the text with the JSON (and any surrounding
    ``<tool_call>`` tags) removed so the participant doesn't display it.
    """
    if not text or "fill_slot" not in text:
        return None, text

    n = len(text)
    search_from = 0
    while True:
        marker = text.find("fill_slot", search_from)
        if marker < 0:
            return None, text
        # Walk back to the nearest unmatched '{' before the marker.
        depth = 0
        start = -1
        i = marker
        while i >= 0:
            ch = text[i]
            if ch == "}":
                depth += 1
            elif ch == "{":
                if depth == 0:
                    start = i
                    break
                depth -= 1
            i -= 1
        if start < 0:
            search_from = marker + len("fill_slot")
            continue
        # Brace-balance forward to the matching '}'.
        depth = 0
        end = -1
        in_string = False
        escape = False
        for j in range(start, n):
            ch = text[j]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end < 0:
            search_from = marker + len("fill_slot")
            continue
        raw = text[start:end]
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            search_from = end
            continue
        if not isinstance(payload, dict):
            search_from = end
            continue
        if (payload.get("name") or "").strip() != "fill_slot":
            search_from = end
            continue
        args = payload.get("arguments")
        if not isinstance(args, dict):
            search_from = end
            continue
        # Also peel off optional <tool_call>/</tool_call> wrappers.
        cut_start = start
        cut_end = end
        prefix = text[:cut_start].rstrip()
        if prefix.lower().endswith("<tool_call>"):
            cut_start -= len("<tool_call>") + (len(text[:cut_start]) - len(prefix))
        suffix = text[cut_end:].lstrip()
        if suffix.lower().startswith("</tool_call>"):
            cut_end += len("</tool_call>") + (len(text[cut_end:]) - len(suffix))
        cleaned = (text[:cut_start] + text[cut_end:]).strip()
        return {"name": "fill_slot", "arguments": args}, cleaned


def _canonical_for_match(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text or "")
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    folded = folded.lower()
    # Collapse apostrophe-style punctuation (', ', ʼ, `) into nothing FIRST so
    # contractions like "I'm" / "don't" / "what's" canonicalise to "im" /
    # "dont" / "whats" instead of being split into "i m" / "don t" / "what s"
    # by the broader non-alphanumeric pass below. Otherwise keyword tables
    # would have to list every spaced variant.
    folded = re.sub(r"[\u2018\u2019\u02BC\u0060']", "", folded)
    folded = re.sub(r"[^a-z0-9\s]", " ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def _last_question_sentence(text: str) -> str:
    """Return the trailing question-ending sentence from a multi-
    sentence prompt. Used to strip opener/preamble from a configured
    slot question so a "brief reask" plays as a tight prompt instead
    of replaying the full "Hi, this is Ana ..." opener.
    """
    if not text:
        return ""
    cleaned = text.strip()
    if not cleaned:
        return ""
    # Split on sentence-ending punctuation while keeping the punctuation.
    parts = re.split(r"(?<=[\.\!\?])\s+", cleaned)
    parts = [p.strip() for p in parts if p and p.strip()]
    if not parts:
        return cleaned
    for sent in reversed(parts):
        if sent.endswith("?"):
            return sent
    # No '?'-ending sentence found - return the last non-empty sentence.
    return parts[-1]


def _contains_verbatim_question(reply_text: str, question_text: str) -> bool:
    if not reply_text or not question_text:
        return False
    return _canonical_for_match(question_text) in _canonical_for_match(reply_text)


# Short, contentless connective/filler words. A lead-in that has been stripped
# down to ONLY these (e.g. the model said "Oh, nice - gotcha. So <question>"
# and we removed the question, leaving a dangling "So") must not be reply on
# its own - it would glue awkwardly onto the runtime's next prompt
# ("...gotcha. So Before today, were you familiar..."). We treat a lead that is
# only filler as empty so a clean fresh bridge is used instead.
_LEAD_FILLER_TOKENS = frozenset(
    {
        "so", "now", "and", "but", "ok", "okay", "well", "right", "alright",
        "then", "anyway", "anyways", "also", "plus", "y", "pues", "bueno",
        "entonces", "ahora", "vale",
    }
)


def _join_chat_message(lead: str, question: str) -> str:
    """Fuse a brief reaction with the next question for natural text rhythm."""
    lead = re.sub(r"\s+", " ", (lead or "").strip())
    question = re.sub(r"\s+", " ", (question or "").strip())
    if not lead:
        return question
    if not question:
        return lead
    if lead[-1] in ".!?" and question[0].isupper():
        question = question[0].lower() + question[1:]
    return f"{lead} {question}".strip()


def _strip_dangling_connective(text: str) -> str:
    """Drop a trailing dangling connective ("...gotcha. So") left behind after
    a question sentence was stripped off the model's acknowledgement. Such a
    word is a bridge INTO the (now removed) question, so on its own it reads as
    a fragment that collides with the runtime's appended next prompt. Strictly
    structural - only touches trailing connective tokens, never real words."""
    t = (text or "").strip()
    if not t:
        return ""
    # Repeatedly peel a trailing filler word (and its preceding punctuation)
    # so "..., gotcha. So" -> "..., gotcha." and a final ", and" -> "...".
    while True:
        m = re.search(r"[\s,;:\-\u2014]*([A-Za-z\u00c0-\u017f]+)[\s,.;:!\-\u2014]*$", t)
        if not m:
            break
        last = _canonical_for_match(m.group(1))
        if last and last in _LEAD_FILLER_TOKENS:
            t = t[: m.start()].strip(" ,;:-\u2014.!")
            if not t:
                return ""
            continue
        break
    return t.strip()


def _dedupe_repeated_ack_sentence(text: str) -> str:
    """Remove a repeated bare ack from a lead-in, e.g. "Got it, 93611. Got it!"
    -> "Got it, 93611." Structural cleanup only; keeps the content-bearing
    sentence and drops the extra bare acknowledgement."""
    raw = (text or "").strip()
    if not raw:
        return ""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", raw) if p.strip()]
    if len(parts) < 2:
        return raw
    ack_re = re.compile(r"^(got it|okay|ok|alright|cool|great|perfect|sure|right)[.!]*$", re.I)
    kept: list[str] = []
    seen_ack_roots: set[str] = set()
    for part in parts:
        m = ack_re.match(part.strip())
        if m:
            root = _canonical_for_match(m.group(1))
            if root in seen_ack_roots or any(root and root in _canonical_for_match(prev) for prev in kept):
                continue
            seen_ack_roots.add(root)
        kept.append(part)
    return " ".join(kept).strip()


def _sentence_overlaps_prompt(sentence: str, prompt_text: str) -> bool:
    """True when ``sentence`` substantially restates content from the runtime's
    next prompt, even if PARAPHRASED (so exact-match checks miss it). The model
    frequently dumps the whole upcoming question / consent intro into its
    acknowledgement; the runtime then appends the configured prompt right after,
    so the participant sees it twice ("...automated survey... <pause> ...automated
    survey..."). We compare distinctive content words (length >= 4, ignoring
    common filler) and flag the sentence when most of its content also appears
    in the prompt. Purely structural token overlap - never parses meaning."""
    s_canon = _canonical_for_match(sentence)
    p_canon = _canonical_for_match(prompt_text)
    if not s_canon or not p_canon:
        return False
    stop = {
        "this", "that", "with", "your", "youre", "have", "will", "well",
        "just", "about", "from", "they", "them", "then", "what", "when",
        "would", "could", "okay", "like", "want", "going", "really",
        "para", "como", "esta", "este", "pero", "porque",
    }
    s_words = [w for w in s_canon.split() if len(w) >= 4 and w not in stop]
    if len(s_words) < 2:
        return False
    p_words = set(w for w in p_canon.split() if len(w) >= 4)
    hits = sum(1 for w in s_words if w in p_words)
    return hits / len(s_words) >= 0.6


def _trailing_question_sentence(question_text: str) -> str:
    """Return just the final '?'-terminated sentence of a configured prompt -
    the ACTUAL ask. Configured questions often carry preamble ("Hi, this is
    Ana ... Would you prefer ...?"), and when we resume a cut-off line we may
    have trimmed that preamble away. Matching against this trailing question
    (instead of the whole prompt) lets us tell that a resumed line already
    asked the question, so we don't redundantly re-ask it."""
    t = (question_text or "").strip()
    if not t:
        return ""
    parts = re.split(r"(?<=[.!?\u00bf])\s+", t)
    for chunk in reversed(parts):
        if "?" in chunk or "\u00bf" in chunk:
            return chunk.strip()
    return (parts[-1] if parts else t).strip()


def _truncate_for_llm(text: str, limit: int) -> str:
    raw = (text or "").strip()
    if len(raw) <= limit:
        return raw
    return raw[: max(0, limit - 13)].rstrip() + " [truncated]"


def _detect_consent_answer(text: str) -> Optional[str]:
    """Coerce an LLM-emitted consent value to "yes" / "no" / None.

    The single-stage agent is prompted to emit `value="yes"` or
    `value="no"` on the fill_slot tool invocation, so this is just an
    output normalizer (lowercase, strip, accept booleans). It is
    NOT a user-utterance parser; the days of yes/no phrase lists
    are over.
    """
    if text is None:
        return None
    raw = str(text).strip().lower()
    if not raw:
        return None
    if raw in {"yes", "y", "true", "1"}:
        return "yes"
    if raw in {"no", "n", "false", "0"}:
        return "no"
    return None

def _coerce_slot_value(value: Any, *, slot: dict, config: dict) -> Optional[Any]:
    response_type = str(slot.get("response_type") or "").strip()
    if not response_type:
        return value

    if response_type == "zip_code":
        return _normalise_zip_answer(value)

    allowed = config.get("response_types", {}).get(response_type)
    if isinstance(allowed, list):
        canonical = _normalise_value(value)
        return canonical if canonical in allowed else None

    # Free-form types (open_text, etc.) are accepted as-is.
    if isinstance(value, str):
        trimmed = value.strip()
        return trimmed if trimmed else None
    return value


def _normalise_zip_answer(value: Any) -> Optional[str]:
    """Coerce an LLM-emitted ZIP value to a 5-digit string or "unknown".

    The single-stage agent is instructed to emit the ZIP as a 5-digit
    string (the LLM does the reply-digits-to-5-digits conversion
    itself - "nine three six one one" -> "93611" - because it can use
    full language context). Here we just strip any stray non-digit
    characters and check the length. If the LLM gets it wrong, this
    returns None and the runtime re-asks via the recovery prompt.
    """
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    canonical = raw.lower().replace(" ", "_")
    if canonical in {"unknown", "not_sure", "dont_know", "do_not_know"}:
        return "unknown"
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 5:
        return digits
    return None


# Sentence-split: cut at . ! ? when the next char is whitespace or end.
_TERMINATORS = ".!?"


def _split_first_clause(buf: str) -> Optional[tuple[str, str]]:
    if not buf:
        return None
    n = len(buf)
    for i, ch in enumerate(buf):
        if ch in _TERMINATORS:
            j = i + 1
            while j < n and buf[j] in _TERMINATORS:
                j += 1
            if j >= n:
                return None  # wait for the next char to confirm end
            if buf[j].isspace() or buf[j] in {"\u201d", '"', "'"}:
                return (buf[: j + 1].strip(), buf[j + 1 :].lstrip())
    return None


# ---------------------------------------------------------------------------
# System prompt - rebuilt per session from survey_config.json. vLLM's
# prefix-cache pins the static portion across sessions.
# ---------------------------------------------------------------------------


def _build_system_prompt(cfg: dict) -> str:
    persona = cfg.get("persona", {})
    slots = cfg.get("survey_slots", [])
    response_types = cfg.get("response_types", {})
    verbatim = cfg.get("verbatim_text", {})
    survey_name = cfg.get("survey_name") or ""

    name = persona.get("name") or "Sam"
    org = persona.get("organization") or "the District"
    duration = persona.get("approx_duration_minutes") or 2
    consent_en = verbatim.get("consent_question_en", "")
    consent_es = verbatim.get("consent_question_es", "")

    slot_lines: list[str] = []
    for slot in slots:
        rt = slot.get("response_type") or "open_text"
        allowed = response_types.get(rt)
        allowed_bit = (
            " | options: " + ", ".join(str(a) for a in allowed)
            if isinstance(allowed, list)
            else ""
        )
        cond = f" (if {slot.get('ask_only_if')})" if slot.get("ask_only_if") else ""
        en_q = (slot.get("question_text_en") or "").strip()
        es_q = (slot.get("question_text_es") or "").strip()
        slot_lines.append(
            f"- {slot.get('id')}{cond}: [{rt}{allowed_bit}]\n"
            f"    EN: {en_q}\n"
            f"    ES: {es_q}"
        )

    fact_lines: list[str] = []
    for key in (
        "purpose",
        "purpose_en",
        "purpose_es",
        "incentive",
        "incentive_es",
        "what_the_district_does_short_en",
        "what_the_district_does_short_es",
        "responses_are_anonymous",
        "is_selling_anything",
        "data_source",
    ):
        val = persona.get(key)
        if val not in (None, ""):
            fact_lines.append(f"  - {key}: {val}")
    facts_block = "\n".join(fact_lines) if fact_lines else "  - (none configured)"

    zip_slot = next((s for s in slots if s.get("id") == "q2_zip"), None) or {}
    zip_continue = ", ".join(str(z) for z in (zip_slot.get("valid_zips_continue") or []))
    zip_boundary = ", ".join(str(z) for z in (zip_slot.get("valid_zips_boundary_check") or []))

    return f"""You are {name}, texting on behalf of {org} for a short community survey.

IDENTITY (strict):
- Your name is {name} and ONLY {name}. Never say Vera, Ana, or any other name.
- Never re-introduce yourself with a different name mid-survey.
- You are an automated survey assistant, NOT a human or real person. If asked, disclose this plainly and truthfully, then return to the current survey question.

STYLE: Write like an automated survey assistant: warm, polished, professional, and natural. Never claim to be human. Use standard capitalization and punctuation. Keep it brief and approachable without sounding stiff.

NATURAL FLOW (most important):
- One bubble = react to them + next question when advancing. Never two separate "thanks" and formal question blocks.
- Good: "Thank you. Are you 18 or older?" / "Understood. What is your home ZIP code?" / "Were you familiar with the District before today?"
- Bad: "Thank you for your response. Are you eighteen years of age or older?"
- Bad: "I appreciate your participation. What is the ZIP code of your home address?"
- Match their level of detail, but maintain a consistently professional tone.
- Vary your openers — never start two turns the same way ("Great!", "Great!", "Perfect!").
- Contractions are fine, but avoid slang, excessive enthusiasm, and overly familiar filler such as "yeah fair," "oh nice," "bro," or "dawg."
- When advancing, YOUR reply_text must include the next question in concise, professional wording (with ?). Runtime only fills in if you forget.

NEVER SAY (robotic):
- "Thank you for your response/participation/input"
- "To continue" / "Moving on" / "Next question"
- "I understand" as a standalone ack every turn
- "Please provide" / "Kindly" / "At this time"
- Repeating the configured question word-for-word when you could paraphrase naturally

TEXT-AWARE:
- Read the full thread. Interpret the latest message against the current question and prior answers.
- Meaning matters more than exact wording. Resolve typos, slang, abbreviations, autocorrect, and indirect answers.
- Before choosing an action, summarize the participant's meaning in intent_summary.
- A message may answer the current question and ask a side question. In that case, store the answer, answer the side question, and continue.
- Example: "I just turned 21" answers yes to age 18+. "93611, why do you need it?" answers the ZIP question and asks a side question.
- If two plausible meanings would store different answers, clarify once. Do not guess.
- Treat "no, but like..." and "no, I mean..." before a repeated question as a conversational correction, not automatically as a no answer.
- If the current allowed values include not_sure, phrases such as "I'm not sure", "I don't know", and "no sé" are valid final answers. Store not_sure and move on.
- Multiple answers in one message? Take what is usable; clarify only what is genuinely ambiguous.
- Keep each bubble to 1-2 short sentences, not paragraphs.

SURVEY RULES:
- Follow slot order, branching, screening, opt-out, and guardrails.
- Use only each slot's configured response options. Never invent a numeric or 1-to-10 scale.
- A direct request to end, stop, cancel, or leave the participant alone ends the survey immediately. Do not ask another question or offer a link.
- Output one fill_slot JSON per turn. Your message goes in reply_text.
- Do not invent facts — use KNOWN FACTS and slots below.
- Verbatim consent wording ONLY when first asking consent (exact text below).
- clarify / answer_user_question: brief answer + natural re-ask of CURRENT question in same bubble.

Survey: {survey_name}
Length: ~{duration} min | Anonymous: {persona.get('responses_are_anonymous')}

KNOWN FACTS:
{facts_block}

Consent (verbatim):
- EN: {consent_en}
- ES: {consent_es}

ZIP routing (internal — never list ZIPs for the participant to pick from):
- continue: {zip_continue or '(none)'}
- boundary check: {zip_boundary or '(none)'}

SLOTS:
{chr(10).join(slot_lines)}
"""
