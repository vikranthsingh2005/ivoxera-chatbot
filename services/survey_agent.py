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
    "deflect_unrelated",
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
                        "gave NO usable answer to the current question. Use it for a "
                        "reasonable, harmless side question even when that question is "
                        "not directly about the survey; redirect only when the request "
                        "cannot be answered safely or reliably. Use 'deflect_unrelated' "
                        "for an UNRELATED personal/general question (favorites, hobbies, "
                        "'tell me a joke', 'are you human', world facts): give a short "
                        "friendly deflection and repeat the current survey question in "
                        "the same reply."
                    ),
                    "enum": [
                        "answer",
                        "ask_next",
                        "repeat_question",
                        "clarify",
                        "acknowledge_off_topic",
                        "redirect_off_topic",
                        "answer_user_question",
                        "deflect_unrelated",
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
                "additional_answers": {
                    "type": "array",
                    "description": (
                        "Additional consecutive survey answers explicitly contained in the same "
                        "participant message, in survey order. Never infer an answer the participant "
                        "did not provide."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "slot_id": {"type": "string"},
                            "value": {
                                "description": "Explicit normalized answer for this additional slot."
                            },
                        },
                        "required": ["slot_id", "value"],
                    },
                    "maxItems": 4,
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
                        "Your full text message to the participant. Write like a real "
                        "person, professional but natural, the way you'd explain "
                        "something to a friend over coffee. One or two short sentences "
                        "max, normal capitalization and punctuation, no em dashes, no "
                        "corporate jargon. React to what they actually said, then ask "
                        "the next thing in your own words. Never sound scripted or like "
                        "a press release. Verbatim consent only when first asking consent."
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
            "description": (
                "What kind of turn this was. When answered_current_question=true the "
                "action MUST be 'answer' (or consent_yes/consent_no/screen_out/"
                "end_session where those apply) with the CURRENT slot's id and the "
                "participant's normalized value: that is the ONLY way an answer is "
                "recorded. 'ask_next' never stores anything and is reserved for an "
                "explicit skip request."
            ),
        },
        "slot_id": {
            "type": "string",
            "description": (
                "The CURRENT slot id: the one the participant just answered or that "
                "is still pending. Never a future slot; use next_slot_id for what "
                "you plan to ask next."
            ),
        },
        "value": {
            "description": "Parsed answer value (string/number/null) when action=answer/consent_yes/consent_no/screen_out/end_session. MUST be null for conversational actions.",
        },
        "additional_answers": {
            "type": "array",
            "description": (
                "Additional consecutive survey answers explicitly supplied in the same message, "
                "in survey order. Leave empty or omit when there are none."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "slot_id": {"type": "string"},
                    "value": {
                        "description": "Explicit normalized answer for this additional slot."
                    },
                },
                "required": ["slot_id", "value"],
            },
            "maxItems": 4,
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
                "Natural chat message: professional but conversational and real, like "
                "you're talking to a friend. Short, no em dashes, no jargon. "
                "Reaction plus the next question in one flowing message when advancing."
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


# Em/en/figure/horizontal dashes. The style guide bans them outright, but the
# model still slips them in ("No problem — we're just starting"), so we swap
# them for plain punctuation deterministically before anything reaches the
# participant.
_DASH_RE = re.compile(r"\s*[\u2012\u2013\u2014\u2015]+\s*")

# A leading stock acknowledgement sentence ("Got it.", "Understood.",
# "Thanks for that.", "Great."). Reflex filler that opens too many turns; we
# drop it when real content follows so the reply gets to the point.
_LEADING_ACK_SENTENCE_RE = re.compile(
    r"^\s*(?:"
    r"got\s+it|gotcha|understood|noted|"
    r"thanks(?:\s+for\s+(?:that|sharing))?|thank\s+you|"
    r"no\s+problem|no\s+worries|"
    r"sure(?:\s+thing)?|okay|ok|alright|all\s+right|"
    r"great|perfect|awesome|wonderful|cool|excellent|fantastic|"
    r"sounds\s+good|(?:that\s+)?makes\s+sense|good\s+to\s+know"
    r")\s*[.!]+\s+",
    re.IGNORECASE,
)

# The model paraphrases the configured "based only on that context" (context the
# assistant just provided) into "based on what you've shared" or "based on your
# previous response", which wrongly credits the participant and reliably
# confuses them. Correct it deterministically.
_CONTEXT_MISATTR_RE = re.compile(
    r"based on (?:what|the information|everything)\s+(?:you'?ve|you have|you)\s+"
    r"(?:shared|told me|said|mentioned|provided|gave me)"
    r"|based on your (?:previous|last|earlier|prior) (?:response|answer|reply|message)",
    re.IGNORECASE,
)

# Help-desk closers the model likes to append after answering a side question
# ("Let me know if you have any other questions!"). They read like a support
# bot, so we strip a trailing one as a backstop to the prompt rule.
_HELP_CLOSER_RE = re.compile(
    r"\s*(?:but\s+)?(?:please\s+)?(?:also\s+)?"
    r"(?:let me know if (?:you (?:have|need)|there(?:'s| is))[^.?!]*"
    r"|feel free to (?:ask|reach out)[^.?!]*"
    r"|(?:i'?m |i am )?happy to (?:help|answer)[^.?!]*"
    r"|hope (?:that|this) helps[^.?!]*"
    r"|if you have any (?:other |more )?questions[^.?!]*)"
    r"[.?!]*\s*$",
    re.IGNORECASE,
)


# Naturalization layer: formal, robotic survey phrasing rewritten into casual
# spoken language. Applied to every participant-facing line (LLM- or
# template-composed) as the FINAL wording pass. These are pure wording swaps -
# they never touch survey state, options, or neutrality. English only; Spanish
# text simply won't match the English patterns and passes through untouched.
_NATURALIZE_PHRASE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    # "Based only on that context, how would you rate..." reads like a form and
    # wrongly implies the respondent must reason only from what we just said.
    (re.compile(r"\bbased\s+(?:only\s+|solely\s+)?on that context\s*,?\s*", re.IGNORECASE),
     "from what you know now, "),
    # "Please/You can choose from:" -> "you can say" (warmer, non-directive).
    (re.compile(r"\b(?:please\s+)?(?:you\s+can\s+)?choose from(?: the following)?\s*:?\s*", re.IGNORECASE),
     "you can say "),
    # Opinion refusal. The robotic "I can't share personal opinions" reads as a
    # brush-off; reframe as not wanting to steer while offering to explain. The
    # tail consumes the rest of that sentence (the "but I can help you share
    # yours" brush-off) so nothing dangles after the rewrite.
    (re.compile(
        r"\bi\s+(?:can'?t|cannot|am\s+not\s+able\s+to|do(?:\s+not|n'?t))\s+"
        r"(?:share|give|offer|provide|have)\s+(?:you\s+)?"
        r"(?:my\s+|any\s+|a\s+)*personal\s+"
        r"(?:opinions?|impressions?|views?|preferences?|thoughts?|feelings?)\b"
        r"[^.!?]*[.!?]?",
        re.IGNORECASE,
    ), "I don't want to influence your answer, but I can explain what the question's getting at."),
    # "I don't have additional details/information about ..." reads as a
    # brush-off; drop the dead-end clause (any real answer before it stays).
    (re.compile(
        r"\s*\bi\s+do(?:\s+not|n'?t)\s+have\s+(?:any\s+)?additional\s+"
        r"(?:details?|information|info)\b[^.!?]*[.!?]?",
        re.IGNORECASE,
    ), ""),
    # Consent brush-off, if the model echoes it. The verbatim consent line is
    # itself reworded in config; this is only a backstop.
    (re.compile(r"\bmay we continue\s*[,:]?\s*(?:yes or no)?\s*\??", re.IGNORECASE),
     "Are you okay continuing?"),
    # "As an AI language model..." / "As an AI, ..." disclaimers read like a
    # generic chatbot; drop the disclaimer clause.
    (re.compile(r"\bas an ai(?:\s+language)?\s+model\b[^.!?]*[.!?]?", re.IGNORECASE),
     ""),
    # "I'm a robot/bot, so I can't have opinions" and similar self-deprecating
    # machine lines. Reframe as Sam the survey assistant staying on task.
    (re.compile(
        r"\b(?:i'?m|i am)\s+(?:just\s+)?(?:a|an)\s+(?:ro)?bot\b[^.!?]*[.!?]?",
        re.IGNORECASE,
    ), "I'm Sam, the survey assistant."),
    (re.compile(
        r"\bi\s+(?:can'?t|cannot|do(?:\s+not|n'?t))\s+have\s+"
        r"(?:any\s+)?(?:personal\s+)?opinions?\b[^.!?]*[.!?]?",
        re.IGNORECASE,
    ), "I'll keep us moving."),
)

# A stray options-only fragment the model sometimes injects BEFORE the actual
# question ("Got it! Yes or no. Do you or someone..."). The real options are
# re-appended at the end by _ensure_closed_options, so an options fragment that
# is followed by more sentence text is spurious and dropped.
_MISPLACED_OPTIONS_RE = re.compile(
    r"(?<=[.!?])\s+(?:yes or no|yes,?\s*no,?\s*(?:or\s+)?not sure|"
    r"yes,?\s*no,?\s*not sure,?\s*(?:or\s+)?prefer not to answer|s[íi] o no)"
    r"[.!]\s+(?=[A-Z¿¡])",
    re.IGNORECASE,
)

# Corporate lead-ins ("To proceed, ..." / "To continue, ...") dropped, keeping
# the following word capitalized as the new sentence start.
_DROP_TRANSITION_RE = re.compile(
    r"(^|[.!?]\s+)to\s+(?:proceed|continue)\s*,?\s*([a-z])",
    re.IGNORECASE,
)


def _naturalize_phrasing(text: str) -> str:
    """Rewrite the known robotic survey phrases into casual spoken language.

    Deterministic and idempotent: safe to run at any layer. Preserves the
    question and its answer options (only the framing words change)."""
    out = text or ""
    if not out:
        return out
    for pattern, repl in _NATURALIZE_PHRASE_SUBS:
        out = pattern.sub(repl, out)
    out = _DROP_TRANSITION_RE.sub(
        lambda m: m.group(1) + m.group(2).upper(), out
    )
    # Re-capitalize the phrases we introduced when they land at a sentence start.
    out = re.sub(
        r"([.!?]\s+)(from what you know now)",
        lambda m: m.group(1) + "From what you know now",
        out,
    )
    out = re.sub(
        r"([.!?]\s+)(you can say)",
        lambda m: m.group(1) + "You can say",
        out,
    )
    # Tidy any punctuation the swaps left behind (e.g. a stray ". ," where a
    # rewrite ended a sentence early). We do NOT blanket-capitalize sentence
    # starts here: the opener and other lines are intentionally lower-case.
    out = re.sub(r"\.\s*[,;]\s*", ". ", out)
    out = re.sub(r"\s+([,.;!?])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def sanitize_participant_text(text: str) -> str:
    """Deterministic cleanup applied to every participant-facing line: replace
    banned dashes with plain punctuation and drop trailing help-desk closers.
    Idempotent, so it is safe to apply at more than one layer."""
    out = (text or "").strip()
    if not out:
        return out
    # Dotted country abbreviations break every period-based sentence splitter
    # in the pipeline ("U.S. Armed Forces" -> "U. S. Armed Forces", or a
    # streamed clause cut off at "...only U."). Normalize to the dotless form,
    # including forms already mangled by a splitter upstream.
    out = re.sub(r"\bU\.\s?S\.\s?A\.?(?=[\s,;:.!?)]|$)", "USA", out)
    out = re.sub(r"\bU\.\s?S\.(?=\s|$)", "US", out)
    # Models sometimes glue sentences together with no space ("Hey
    # there!Would you..."). Uppercase-after-punctuation only, so URLs and
    # decimals are untouched.
    out = re.sub(r"([.!?])([A-Z¿¡])", r"\1 \2", out)
    out = re.sub(r"\s*\n+\s*", " ", out)
    if _DASH_RE.search(out):
        out = _DASH_RE.sub(", ", out)
        out = re.sub(r",\s*,", ",", out)
        out = re.sub(r"\s+,", ",", out)
        out = re.sub(r",\s*([.?!;:])", r"\1", out)
    if _CONTEXT_MISATTR_RE.search(out):
        # A misattribution ("based on your previous response") wrongly credits
        # the participant for context WE gave. Rewrite to the same neutral,
        # casual phrase the naturalizer uses everywhere else.
        out = _CONTEXT_MISATTR_RE.sub("from what you know now", out)
    out = _naturalize_phrasing(out)
    # Drop a misplaced options fragment wedged between an acknowledgement and
    # the real question ("Got it! Yes or no. Do you..." -> "Got it! Do you...").
    out = _MISPLACED_OPTIONS_RE.sub(" ", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    # NOTE: leading acknowledgements ("Got it.", "Thanks for that.") are NOT
    # stripped here. They are the model's human reaction to what the
    # participant said; removing them left every turn opening cold with the
    # bare question, which participants read as robotic. Only a REPEATED ack
    # (same opener as the previous turn) is dropped, and that requires
    # history, so it lives in _participant_facing_text.
    # Only strip a closer when there is real content before it, so we never
    # blank out a whole (short) reply.
    stripped = _HELP_CLOSER_RE.sub("", out).strip()
    if stripped and stripped != out and len(stripped) >= 3:
        out = stripped
        if out and out[-1] not in ".?!":
            out += "."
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
    # Slots whose one-time prefix_text (Path-B context paragraph, etc.)
    # has already been reply. Stops us from playing the same context
    # block twice if the slot gets re-asked / clarified.
    prefix_played: set = field(default_factory=set)

    # Open-ended answer that looked like a joke / off-scope / ambiguous
    # suggestion and was HELD (not recorded) pending the participant's
    # confirmation. When set and the participant confirms ("yes, record that"),
    # this exact text is stored and the survey advances. Cleared once resolved.
    pending_open_text_candidate: Optional[str] = None
    pending_open_text_slot: Optional[str] = None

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
                r"\b(?:end|stop|cancel|quit)\s+(?:(?:this|the|my)\s+)?(?:survey|chat)\b|"
                r"\b(?:please\s+)?(?:end|stop|cancel|quit)\s+(?:this|it)\b|"
                r"\b(?:can|could|would)\s+you\s+(?:please\s+)?(?:end|stop|cancel)\s+(?:this|it|the\s+(?:survey|chat))\b|"
                r"\bi(?:'?m| am)\s+done\b|\bleave\s+me\s+alone\b|"
                r"\bi\s+(?:actually\s+)?(?:want|need|have)\s+to\s+(?:leave|go)(?:\s+now)?\b|"
                r"\bi\s+(?:might|may|probably)\s+(?:(?:need|have)\s+to\s+)?(?:leave|go)(?:\s+soon|\s+now)?\b|"
                r"\bi\s+(?:might|may)\s+(?:need|have)\s+to\s+(?:head\s+out|get\s+going)\b|"
                r"\b(?:i(?:'?ve| have)\s+got\s+to|i\s+gotta|gotta)\s+(?:leave|go)\b|"
                r"\b(?:goodbye|good bye|bye bye|bye|gotta go)\b|"
                r"\bdon'?t\s+(?:contact|message|ask)\s+me\b|"
                r"\bi\s+(?:do\s+not|don'?t)\s+want\s+to\s+continue\b|"
                r"\b(?:termina|termine|det[eé]n|para)\s+(?:esta|la)?\s*(?:encuesta|conversaci[oó]n)\b|"
                r"\bd[eé]jame\s+en\s+paz\b",
                low,
            )
        )

    @staticmethod
    def _explicit_skip_request(text: str) -> bool:
        """Return True only when the participant clearly asks to skip ahead."""
        low = re.sub(r"\s+", " ", (text or "").lower()).strip()
        return bool(
            re.search(
                r"\b(?:skip\s+(?:this|it)|move\s+on|next\s+question|"
                r"ask\s+(?:me\s+)?the\s+next|go\s+to\s+the\s+next)\b",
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

    # ------------------------------------------------------------------ openers
    async def opener(self) -> AsyncIterator[tuple[str, str]]:
        """Emit the first turn via the LLM (language pick)."""
        opener_lang = "es" if (self.state.language or "").startswith("es") else "en"
        name = self._persona_name()
        org = self.persona.get("organization") or "Clovis Veterans Memorial District"
        task = (
            f"Write the OPENING text for this survey chat thread.\n"
            f"You are {name} from {org}.\n"
            "Greet them the way a friendly person texts, short and warm, say who you are and that it's a quick "
            "community survey, then ask English or Spanish. "
            f"Something with the energy of: \"Hi! I'm {name} with {org}, running a quick community survey. "
            "Would you rather do it in English or Spanish?\" but in your own words.\n"
            "1-2 short sentences. No stiff phrasing like 'Would you prefer to continue this conversation in'. "
            "Do not mention Vera or any other name."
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
                f"hey! i'm {name}, doing a quick community survey for {org}. "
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

    @staticmethod
    def _asks_about_bot_itself(text: str) -> bool:
        """A direct question about the bot itself ("who are you", "what are
        you", "what r u", caps, typos). Answers to these must never be
        suppressed or scrubbed: when a participant re-asks, answering again
        patiently (in fresh words) is the human behavior, and dodging with
        only the survey question is the robotic one."""
        t = (text or "").strip()
        if not t:
            return False
        if re.search(
            r"\b(?:who|what)\s+(?:are|r|is|was)\s+(?:you|u|ya|yiy|this|dis)\b|"
            r"\byour name\b|\bwho is this\b|"
            r"\bquien eres\b|\bqu[eé] eres\b|\bc[oó]mo te llamas\b|\bcomo te llamas\b",
            t,
            re.IGNORECASE,
        ):
            return True
        return bool(
            SurveyAgent._text_has_question(t)
            and re.search(r"\b(?:you|u|ur|yourself)\b", t, re.IGNORECASE)
            and re.search(r"\b(?:who|what)\b", t, re.IGNORECASE)
        )

    def _strip_reintroduction(self, text: str) -> str:
        """Drop a replayed self-introduction ("Hi there! My name is Sam from
        Clovis Veterans Memorial District.") once the assistant has already
        introduced itself. The model copies the opening greeting from history
        when steering back to the language question after small talk, so the
        participant sees the exact same intro twice, the single most robotic
        thing a "person" can do in a chat. Only the full greeting-shaped intro
        (name + organization) is scrubbed, so a direct identity answer like
        "My name is Sam." survives."""
        t = (text or "").strip()
        if not t:
            return t
        name = re.escape(self._persona_name() or "")
        if not name:
            return t
        already_introduced = any(
            turn.get("role") == "assistant"
            and re.search(
                rf"\b(?:my name is|i'?m|i am|soy|me llamo)\s+{name}\b",
                turn.get("content") or "",
                re.IGNORECASE,
            )
            for turn in self.state.history
        )
        if not already_introduced:
            return t
        # A direct identity/name question deserves a direct "I'm Sam..."
        # answer; never scrub that. This must stay GENEROUS: any question
        # about the bot itself ("who are you", "what are you", "what r u",
        # "WHAT ARE YIY") keeps the model's answer intact. Scrubbing an
        # identity answer to a direct identity question is what produced the
        # "Hey! English or Spanish?" dodge participants read as robotic.
        last_user = next(
            (
                turn.get("content") or ""
                for turn in reversed(self.state.history)
                if turn.get("role") == "user"
            ),
            "",
        )
        if self._asks_about_bot_itself(last_user) or self._asks_about_automation_identity(
            last_user
        ):
            return t
        # Strip only the intro sentence itself; a warm greeting before it
        # ("Hey there!") is a fine social beat and stays.
        intro_re = re.compile(
            rf"[^.!?]*\b(?:my name is|i'?m|i am|soy|me llamo)\s+{name}\b"
            rf"[^.!?]*\b(?:from|with|for|de|del?|para)\b[^.!?]*[.!?]\s*",
            re.IGNORECASE,
        )
        out = intro_re.sub("", t).strip()
        if out != t:
            logger.info(
                "[agent] stripped replayed self-introduction session_id=%s",
                self.state.session_id,
            )
            if out and out[:1].islower():
                out = out[:1].upper() + out[1:]
        return out

    def _drop_repeated_opening_ack(self, text: str) -> str:
        """Keep the model's opening reaction ("Got it.", "No worries, plenty
        of folks haven't.") unless the PREVIOUS assistant turn opened with the
        same sentence. A varied human reaction each turn is warm; the identical
        opener twice in a row is the tic that reads as canned."""
        t = (text or "").strip()
        first = re.match(r"[^.!?]*[.!?]+", t)
        if not first:
            return t
        rest = t[first.end():].lstrip()
        if len(rest) < 8:
            return t
        canon = re.sub(r"[^a-z]+", "", first.group(0).lower())
        if not canon:
            return t
        prev = next(
            (
                turn.get("content") or ""
                for turn in reversed(self.state.history)
                if turn.get("role") == "assistant"
            ),
            "",
        )
        pfirst = re.match(r"[^.!?]*[.!?]+", prev.strip())
        if pfirst and re.sub(r"[^a-z]+", "", pfirst.group(0).lower()) == canon:
            return rest[:1].upper() + rest[1:] if rest[:1].islower() else rest
        return t

    def _participant_facing_text(self, text: str) -> str:
        text = _scrub_legacy_persona_names(text, self._persona_name())
        text = self._strip_reintroduction(text)
        text = self._drop_repeated_opening_ack(text)
        # Identity disclosure must not depend only on prompt compliance.
        # Skip truthful denials ("I'm an automated assistant, NOT a real
        # person"): rewriting those produced "not an automated survey
        # assistant", the exact lie this guard exists to prevent.
        text = re.sub(
            r"(?<!\bnot )(?<!\bnever )\b(?:a|just a)\s+real\s+(?:human\s+)?person\b",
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
        # Remove a few model habits that sound unprofessional or create doubled
        # transition words before a configured question.
        text = re.sub(
            r"^\s*(?:yeah\s+fair|oh\s+nice|mm\s+okay|right\s*,?\s*makes\s+sense|alright)\b"
            r"[\s,!.\-\u2014]*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"^\s*(?:alright\s+so|got\s+it\s+(?=based\b))\b[\s,!.\-\u2014]*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = sanitize_participant_text(text)
        if text and text[:1].islower():
            text = text[:1].upper() + text[1:]
        return text

    @staticmethod
    def _asks_which_model(text: str) -> bool:
        normalized = re.sub(r"[^a-z0-9áéíóúüñ. ]+", " ", (text or "").lower())
        normalized = re.sub(r"\s+", " ", normalized).strip()
        patterns = (
            r"\b(?:which|what|what kind of|what type of|whats|what's)\b.*"
            r"\b(?:llm|a\.?i\.?|model|language model|chatbot|bot|gpt|"
            r"gemini|claude|llama|qwen|neural net)\b",
            r"\b(?:llm|a\.?i\.?|model|language model|chatbot|gpt)\b\s+(?:are|r)\s+you\b",
            r"\bare you (?:chatgpt|gpt|claude|gemini|llama|qwen)\b",
            r"\bwhat (?:are you (?:built|running|powered) (?:on|by|with)|powers you)\b",
            r"\bqu[eé] (?:llm|modelo|ia|inteligencia artificial)\b",
        )
        return any(re.search(pattern, normalized) for pattern in patterns)

    @classmethod
    def _asks_about_automation_identity(cls, text: str) -> bool:
        normalized = re.sub(r"[^a-záéíóúüñ]+", " ", (text or "").lower()).strip()
        patterns = (
            r"\bare you (?:a )?(?:human|person|real person|bot|robot|ai)\b",
            r"\bis this (?:a )?(?:human|person|real person|bot|robot|ai|automated)\b",
            r"\bam i (?:talking|speaking|chatting) (?:to|with) (?:a )?(?:human|person|bot|robot|ai)\b",
            r"\bare you (?:an? )?(?:employee|staff member|worker|representative)\b",
            r"\b(?:are|aren't|arent) you (?:actually )?(?:employed|working) (?:there|for them|for the district)\b",
            r"\beres (?:un |una )?(?:humano|humana|persona|bot|robot|ia)\b",
            r"\b(?:esto|esta encuesta) es (?:un |una )?(?:bot|robot|ia|automatizada)\b",
        )
        if any(re.search(pattern, normalized) for pattern in patterns):
            return True
        return cls._asks_which_model(text)

    def _automation_identity_reply(self, user_text: str = "") -> str:
        name = self._persona_name()
        lower = (user_text or "").lower()
        asks_employee = bool(
            re.search(
                r"\b(?:employee|staff member|worker|representative|employed|working there)\b",
                lower,
            )
        )
        if self._asks_which_model(user_text):
            # "which LLM/AI/model are you" - answer the identity, don't guess or
            # disclose an internal model name.
            if (self.language or "en").lower().startswith("es"):
                return (
                    f"Soy {name}, un asistente automatizado de encuestas del Distrito, "
                    "no una IA de propósito general, y no comparto detalles del modelo."
                )
            return (
                f"I'm {name}, an automated survey assistant for the District, not a "
                "general-purpose AI, and I don't share the underlying model details."
            )
        if (self.language or "en").lower().startswith("es"):
            disclosure = (
                f"Soy {name}, un asistente automatizado de encuestas del Distrito, no un empleado."
                if asks_employee
                else f"Soy {name}, un asistente automatizado de encuestas, no una persona."
            )
        else:
            disclosure = (
                f"I'm {name}, an automated survey assistant for the District, not an employee."
                if asks_employee
                else f"I'm {name}, an automated survey assistant, not a human."
            )
        return disclosure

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
            f"Your name is {name}, never Vera, Ana, or any other name. "
            "Write one short message like a real person would, professional but natural and "
            "conversational, with normal capitalization. No em dashes, no corporate jargon, "
            "no slang or overly familiar filler. Plain text only, no JSON, no tools."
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

    async def _compose_varied_reply_after_repeat(
        self,
        *,
        user_text: str,
        pre_action_question: str,
    ) -> str:
        """The main decision produced a near-verbatim repeat of its previous
        reply. Instead of falling back to a bare restated question (which
        ignores what the participant just said and reads as robotic), ask the
        LLM for a fresh reply WITH the recent conversation in view, explicitly
        told not to reuse its previous wording."""
        recent = self.state.recent_turns(6)
        convo = "\n".join(
            f"{'Them' if t['role'] == 'user' else 'You'}: {t['content'][:200]}"
            for t in recent
        )
        q = (pre_action_question or self._current_slot_question_text() or "").strip()
        task = (
            "Here is the recent conversation:\n"
            f"{convo}\n"
            f"Them: {user_text[:200]}\n\n"
            "Reply to their latest message like a person would. You already said "
            "your previous line, so do NOT reuse that wording; respond to what "
            "they actually said in fresh words. If they asked you something "
            "(like how you're doing), actually answer it warmly first."
            + (
                f" If it fits naturally, steer back to the pending question: {q!r}."
                if q
                else ""
            )
        )
        reply = await self._compose_participant_line_via_llm(task=task, retries=2)
        # If the fresh attempt still landed on the same wording, let the
        # caller fall back rather than emit the repeat we tried to avoid.
        if reply and self._is_repeated_explanation(
            candidate_text=reply,
            candidate_action="clarify",
            active_slot=self.state.current_slot,
            user_text=user_text,
        ):
            return ""
        return reply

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
        task += "One short, natural message like a real person would write; end with ? if you are asking something."
        return await self._compose_participant_line_via_llm(task=task, retries=3)

    # No survey slot is forced to verbatim wording anymore. Every question is
    # paraphrased naturally by the model so nothing sounds scripted. Consent is
    # the one exception, and it runs through its own verbatim mechanism (the
    # "consent" virtual slot + verbatim_text), not through this set.
    _EXACT_PROMPT_SLOTS: frozenset[str] = frozenset()

    @classmethod
    def _slot_requires_exact_prompt(cls, slot_id: Optional[str]) -> bool:
        return bool(slot_id and slot_id in cls._EXACT_PROMPT_SLOTS)

    # Paraphrasing survey questions is fine, but a closed question must always
    # tell the participant HOW to answer. When the model rephrases a prompt it
    # sometimes drops the option list (e.g. "are you 18 or older?" losing
    # "yes or no"), which leaves the participant guessing. For each closed
    # response type we keep the natural option phrase plus the signals that
    # tell us the options already survived the paraphrase, so we only re-append
    # when they are actually missing.
    _CLOSED_OPTION_SPECS: dict[str, dict[str, dict[str, Any]]] = {
        "yes_no": {
            "en": {"phrase": "yes or no", "signals": (r"\byes\b", r"\bno\b")},
            "es": {"phrase": "sí o no", "signals": (r"\bs[íi]\b", r"\bno\b")},
        },
        "yes_no_unsure": {
            "en": {
                "phrase": "yes, no, or not sure",
                "signals": (r"\byes\b", r"\bno\b", r"not sure|unsure"),
            },
            "es": {
                "phrase": "sí, no o no está seguro",
                "signals": (r"\bs[íi]\b", r"\bno\b", r"no est[áa] seguro|no sabe"),
            },
        },
        "yes_no_prefer_not": {
            "en": {
                "phrase": "yes, no, not sure, or prefer not to answer",
                "signals": (r"\byes\b", r"\bno\b", r"prefer"),
            },
            "es": {
                "phrase": "sí, no, no está seguro o prefiere no responder",
                "signals": (r"\bs[íi]\b", r"\bno\b", r"prefiere"),
            },
        },
        "scale_sentiment": {
            "en": {
                "phrase": (
                    "very positive, somewhat positive, neutral, somewhat "
                    "negative, very negative, or not sure"
                ),
                "signals": (r"positive", r"negative"),
            },
            "es": {
                "phrase": (
                    "muy positiva, algo positiva, neutral, algo negativa, "
                    "muy negativa o no está seguro"
                ),
                "signals": (r"positiv", r"negativ"),
            },
        },
        "scale_confidence": {
            "en": {
                "phrase": "a great deal, a fair amount, not much, none at all, or not sure",
                "signals": (r"great deal", r"none"),
            },
            "es": {
                "phrase": "mucha, bastante, poca, ninguna o no está seguro",
                "signals": (r"mucha", r"ninguna"),
            },
        },
    }

    def _closed_option_spec(
        self, slot_id: Optional[str], language: Optional[str]
    ) -> Optional[dict[str, Any]]:
        if not slot_id:
            return None
        slot = self._slot_definition(slot_id)
        if not slot:
            return None
        rtype = str(slot.get("response_type") or "").strip()
        lang = (language or self.language or "en").strip().lower()
        by_lang = self._CLOSED_OPTION_SPECS.get(rtype)
        if not by_lang:
            return None
        return by_lang.get("es" if lang.startswith("es") else "en")

    def _reply_states_closed_options(
        self, text: str, slot_id: Optional[str], language: Optional[str]
    ) -> bool:
        """True when ``text`` already lists the answer options for a closed
        slot (or the slot is not one we guard)."""
        spec = self._closed_option_spec(slot_id, language)
        if not spec:
            return True
        low = (text or "").lower()
        return all(re.search(signal, low) for signal in spec["signals"])

    def _missing_closed_options_phrase(
        self, text: str, slot_id: Optional[str], language: Optional[str]
    ) -> str:
        """Return a compact, capitalized options question (e.g. "Yes or no?")
        when ``text`` dropped the answer options for a closed slot; otherwise
        an empty string."""
        spec = self._closed_option_spec(slot_id, language)
        if not spec or self._reply_states_closed_options(text, slot_id, language):
            return ""
        phrase = str(spec["phrase"]).strip()
        if not phrase:
            return ""
        return f"{phrase[:1].upper()}{phrase[1:]}?"

    def _ensure_closed_options(
        self, text: str, slot_id: Optional[str], language: Optional[str] = None
    ) -> str:
        """Append the option list to a closed-question prompt when a paraphrase
        dropped it, so the participant is never left guessing how to answer."""
        clean = (text or "").strip()
        if not clean:
            return clean
        options = self._missing_closed_options_phrase(clean, slot_id, language)
        if not options:
            return clean
        return f"{clean.rstrip()} {options}".strip()

    async def _llm_followup_from_hint(
        self,
        *,
        hint: str,
        slot_id: Optional[str] = None,
        lead_in: str = "",
    ) -> str:
        slot = slot_id or self.state.current_slot or ""
        if (
            self._slot_requires_exact_prompt(slot)
            or slot == "consent"
            or self.state.current_slot == "consent"
        ) and (hint or "").strip():
            exact = f"{(lead_in or '').strip()} {(hint or '').strip()}".strip()
            return self._participant_facing_text(
                _dedupe_repeated_ack_sentence(exact)
            )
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
        task += "1-2 short, natural sentences like a real person would write."
        composed = await self._compose_participant_line_via_llm(task=task, retries=3)
        if composed:
            return self._ensure_closed_options(composed, slot, self.language)
        if not self._llm_budget_exhausted(1.0):
            composed = await self._compose_participant_line_via_llm(
                task=f"Ask the participant about this in your own words: {hint!r}",
                retries=2,
            )
            if composed:
                return self._ensure_closed_options(composed, slot, self.language)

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
        return f"Of course. {question}"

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

    @staticmethod
    def _slot_topic_group(slot_id: Optional[str]) -> str:
        slot = str(slot_id or "")
        if slot.startswith("q4_"):
            return "q4_role"
        if slot.startswith("q6_value_"):
            return "q6_value"
        if slot.startswith("q7_dollars_"):
            return "q7_dollars"
        return slot

    def _reply_asks_wrong_slot_topic(
        self, reply_text: str, active_slot: Optional[str]
    ) -> bool:
        """Detect a model-written question for a different survey slot.

        Conversational actions do not advance state. If their reply asks a
        future question, the participant sees one slot while the runtime still
        validates against another, which creates the repeated-slot loops seen
        in field logs. Exact configured prompts are handled elsewhere; these
        topic signatures catch natural paraphrases as well.
        """
        active_group = self._slot_topic_group(active_slot)
        if not active_group or not reply_text:
            return False
        question_parts = [
            part.strip()
            for part in re.split(r"(?<=[?!])\s+", reply_text)
            if "?" in part or "¿" in part
        ]
        if not question_parts:
            return False

        topic_patterns: tuple[tuple[str, str], ...] = (
            ("q1_age", r"\b(?:18|eighteen|adult|years?\s+or\s+older)\b"),
            ("q2_zip", r"\b(?:zip|postal)\s*(?:code)?\b"),
            ("q2a_boundary", r"\b(?:clovis\s+unified|school\s+district\s+boundar)"),
            ("q3_familiar_with_district", r"\b(?:familiar|before\s+today|heard\s+of)\b"),
            ("q4_role", r"\b(?:what.*district.*(?:do|responsible)|what\s+comes\s+to\s+mind)\b"),
            ("q5_attended_event", r"\battend(?:ed)?\b.*\bcommunity\s+event\b"),
            ("q5_visited_heritage", r"\bvisit(?:ed)?\b.*\bheritage\s+center\b"),
            ("q5_facility_visit", r"\b(?:district'?s?\s+facility|facility)\b.*\b(?:meeting|event)\b"),
            ("q7_dollars", r"\b(?:public\s+dollars?|public\s+funds?|taxpayer\s+money)\b"),
            ("q8_confidence_unaware", r"\bconfidence\b.*\b(?:district|run|managed|gestiona)\b"),
            ("q9_open_suggestion", r"\b(?:one\s+thing|more\s+of|less\s+of|start\s+doing|better\s+serve)\b"),
            ("q10_military_connection", r"\b(?:household|connection)\b.*\bmilitary\s+service\b"),
            ("closeout_link_request", r"\b(?:send|want|like)\b.*\b(?:website\s+)?link\b"),
            ("q6_value", r"\b(?:value\s+to\s+the\s+community|overall\s+impression)\b"),
        )
        for question in question_parts:
            low = re.sub(r"\s+", " ", question.lower())
            # A generic hand-back is not a survey slot question.
            if re.search(r"\b(?:continue|keep\s+going|seguir|continuar)\b", low):
                continue
            matched_groups = {
                group for group, pattern in topic_patterns if re.search(pattern, low)
            }
            if matched_groups and active_group not in matched_groups:
                return True
        return False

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
        "deflect_unrelated",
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
        "deflect_unrelated",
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
        """Reject only structurally inconsistent LLM tool calls.

        A conversational action cannot carry a slot value. The runtime never
        converts such an action into an answer, regardless of participant text
        or any earlier model output.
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
        return True, ""

    def _normalize_conversational_action_value(
        self,
        tool_call: Optional[dict[str, Any]],
        pre_action_slot: Optional[str],
    ) -> Optional[dict[str, Any]]:
        """Strip an illegal ``value`` from a conversational action (the schema
        requires ``value=null`` for these).

        Python NEVER fills a slot here. A slot is only ever filled when the LLM
        itself returns an answer action - the runtime must not decide to fill a
        slot on the model's behalf. When the model instead put its answer to a
        side question into ``value`` on a conversational action (e.g. writing
        "The purpose of this survey is..." while choosing ``answer_user_question``),
        we keep the conversational action, drop the stray value, and make sure
        that text still reaches the participant via ``reply_text``. The side
        question gets answered, and the slot stays open for the model to fill
        on a later turn when the participant actually answers it.

        Returns a repaired tool_call, or ``None`` when no normalization applies.
        """
        if not tool_call:
            return None
        action = _tool_action_from_payload(tool_call)
        if action not in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE:
            return None
        args = dict(tool_call.get("arguments") or {})
        value = args.get("value")
        if value is None or str(value).strip() == "":
            return None

        slot_id = pre_action_slot or self.state.current_slot
        # Preserve the conversational action; never fabricate a slot answer from
        # the stray value.
        repaired = dict(args)
        if not str(repaired.get("reply_text") or "").strip():
            repaired["reply_text"] = str(value).strip()
        repaired["value"] = None
        repaired["slot_id"] = slot_id
        repaired["next_slot_id"] = slot_id
        return {"name": "fill_slot", "arguments": repaired}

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
        # A repair may only retain or discard the value that the main LLM
        # explicitly emitted. It cannot import a candidate from another stage.
        effective_value = value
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
            "Output ONE JSON "
            "object with keys exactly: action, slot_id, value, "
            "next_slot_id, reply_text. No prose.\n\n"
            f"inconsistency_reason={reason!r}\n"
            f"original_action={action!r}\n"
            f"slot_id={slot_id!r}\n"
            f"response_type={response_type!r}\n"
            f"original_value={value!r}\n"
            f"original_reply_text={original_reply!r}\n"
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
        # The repair LLM must explicitly return any value it wants applied.
        # Never copy a candidate into a slot on its behalf.
        if (
            new_value is None
            and new_action not in SurveyAgent._CONVERSATIONAL_ACTIONS_NO_VALUE
        ):
            return None, {
                "reason": "repair_missing_explicit_value",
                "rejected": True,
            }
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

    async def _repair_semantically_inconsistent_decision(
        self,
        *,
        tool_call: dict[str, Any],
        messages: list[dict[str, Any]],
        active_slot: Optional[str],
    ) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
        """Use a second guided LLM decision when its own fields conflict.

        Python never derives the missing value. The retry must explicitly emit
        it, or the original conversational decision remains non-advancing.
        """
        args = dict(tool_call.get("arguments") or {})
        action = _tool_action_from_payload(tool_call)
        says_answered = args.get("answered_current_question") is True
        says_not_answered = args.get("answered_current_question") is False
        has_answer_shape = (
            action == "answer"
            and str(args.get("slot_id") or "").strip() == str(active_slot or "").strip()
            and args.get("value") is not None
            and str(args.get("value")).strip() != ""
        )
        nonanswer_with_active_value = bool(
            action != "answer"
            and str(args.get("slot_id") or "").strip() == str(active_slot or "").strip()
            and args.get("value") is not None
            and str(args.get("value")).strip() != ""
        )
        intent_summary = str(args.get("intent_summary") or "").lower()
        q4_unknown_plus_question_review = bool(
            active_slot == "q4_no_open"
            and action != "answer"
            and args.get("also_asked_question") is True
            and re.search(
                r"\b(?:no idea|does not know|doesn'?t know|unsure what|not sure what)\b",
                intent_summary,
            )
        )
        missing_answer_after_yes = says_answered and not has_answer_shape
        invented_answer_after_no = says_not_answered and has_answer_shape
        latest_user = next(
            (
                str(entry.get("content") or "").strip()
                for entry in reversed(self.state.history)
                if entry.get("role") == "user"
            ),
            "",
        )
        latest_canon = _canonical_for_match(latest_user)
        short_contextual_reply = bool(
            len(latest_canon.split()) <= 5
            and re.fullmatch(
                r"(?:yes+|yep+|yeah+|yes+ i do+|yeah+ i do+|no+|nope+|sure|i do+|i dont|i do not|it is|it isnt|"
                r"thats right|that is right|i think so|probably|maybe)",
                latest_canon,
            )
        )
        active_question = self._slot_question_text_for(active_slot, self.language)
        last_assistant = self._last_assistant_turn()
        active_question_was_last = bool(
            active_question
            and (
                _contains_verbatim_question(last_assistant, active_question)
                or _sentence_overlaps_prompt(last_assistant, active_question)
            )
        )
        reference_review = bool(
            has_answer_shape
            and short_contextual_reply
            and not active_question_was_last
        )
        intro_match = re.search(
            r"\b(?:i'?m|i am|my name is|this is)\s+([a-z][a-z'\-]{1,30})\b",
            latest_user.lower(),
        )
        introduced_name = (
            intro_match.group(1)
            if intro_match
            and intro_match.group(1)
            not in {"not", "unsure", "sure", "here", "ready", "done", "okay"}
            else ""
        )
        self_introduction_review = bool(
            introduced_name
            and action in {"clarify", "repeat_question", "ask_next"}
        )
        explicit_skip_request = bool(
            active_slot not in {"language_pick", "consent", "q1_age", "q2_zip", "q2a_boundary"}
            and self._explicit_skip_request(latest_user)
        )
        explicit_skip_review = bool(explicit_skip_request and action != "ask_next")
        unrequested_skip_review = bool(action == "ask_next" and not explicit_skip_request)
        if not (
            missing_answer_after_yes
            or invented_answer_after_no
            or reference_review
            or self_introduction_review
            or explicit_skip_review
            or nonanswer_with_active_value
            or unrequested_skip_review
            or q4_unknown_plus_question_review
        ):
            return None, {}
        if self._llm_budget_exhausted(2.0):
            return None, {"reason": "semantic_repair_skipped_budget"}

        slot_def = self._slot_definition(active_slot) if active_slot else None
        if missing_answer_after_yes:
            contradiction = "answered_current_question=true but no valid active-slot answer was returned"
        elif invented_answer_after_no:
            contradiction = "answered_current_question=false but an active-slot value was invented"
        elif reference_review:
            contradiction = (
                "a short context-dependent reply was assigned to the active survey slot even "
                "though the immediately previous assistant message did not ask that survey question"
            )
        elif self_introduction_review:
            contradiction = (
                "the participant introduced themselves, but the response treated their name as "
                "unclear or immediately repeated the survey question"
            )
        elif nonanswer_with_active_value:
            contradiction = (
                "a non-answer action carried an explicit normalized value for the active slot; "
                "if that value reflects the participant's meaning, this must be action=answer"
            )
        elif unrequested_skip_review:
            contradiction = (
                "action=ask_next was used even though the participant did not explicitly ask "
                "to skip or move to the next survey question"
            )
        elif q4_unknown_plus_question_review:
            contradiction = (
                "the participant gave a usable open-text answer that they have no idea what "
                "the District does and also asked for an explanation, but the decision discarded "
                "the answer instead of storing it"
            )
        else:
            contradiction = (
                "the participant explicitly requested the next question, but the decision did "
                "not use action=ask_next and therefore would remain stuck on the current slot"
            )
        correction = (
            "Your structured decision contradicts its semantic analysis: "
            f"{contradiction}. Re-read the latest participant message and return one "
            "corrected fill_slot decision. If it answers the active question, use "
            "action=answer, the active slot_id, and an explicit normalized value. "
            "action=ask_next NEVER records an answer and slot_id must NEVER be a "
            "future slot: if the participant just supplied the answer, the only "
            "correct decision is action=answer with slot_id=active_slot and their "
            "value; the runtime advances to the next question by itself. "
            "If it also asks a question, answer that in reply_text and proceed "
            "naturally. Do not ask the already-answered question again. If the "
            "earlier semantic conclusion was wrong, set answered_current_question=false "
            "and choose the correct conversational action. Python will not infer a "
            "value for you. For a short reply such as 'yes I do' or 'yeah it is', "
            "resolve what it refers to from the immediately preceding exchange. Do not "
            "apply it to a silently pending survey question when it answers side conversation.\n"
            "If the participant introduced themselves, acknowledge their name naturally, use a "
            "non-advancing conversational action, and do not ask them to clarify their name.\n"
            "If they explicitly requested to skip or move to the next question, use action=ask_next, "
            "return no slot value, and place a brief transition in reply_text.\n"
            "If they did not request a skip, do not use ask_next. For a social acknowledgement, "
            "respond naturally and use repeat_question to return to the pending question without "
            "advancing it.\n"
            "For q4_no_open, 'I have no idea', 'I don't know', or an equivalent uncertainty is "
            "a valid open-text answer. If it is followed by 'what is it?' or another side question, "
            "use action=answer, preserve the participant's own answer in value, answer the side "
            "question in reply_text, and advance.\n"
            "For opinion/rating questions, never choose an opinion for the participant. 'You tell "
            "me' or 'what do you think?' alone is a request for information, not a not_sure answer. "
            "Keep the slot pending and explain that the choice is theirs.\n"
            f"active_slot={active_slot!r}\n"
            f"allowed_values={(slot_def or {}).get('allowed_values')!r}\n"
            f"last_assistant_message={last_assistant!r}\n"
            f"latest_participant_message={latest_user!r}\n"
            f"previous_decision={json.dumps(args, ensure_ascii=False)}"
        )
        try:
            result = await asyncio.wait_for(
                self.llm.chat_blocking(
                    messages=list(messages) + [{"role": "user", "content": correction}],
                    max_tokens=384,
                    temperature=0.12,
                    top_p=0.9,
                    presence_penalty=0.0,
                    disable_thinking=True,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "fill_slot_decision_repair",
                            "schema": FILL_SLOT_JSON_SCHEMA,
                        },
                    },
                ),
                timeout=max(2.0, self._llm_time_left()),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[agent] semantic decision repair failed session_id=%s error=%s",
                self.state.session_id,
                exc,
            )
            return None, {"reason": f"semantic_repair_error:{exc}"}

        raw = str((result or {}).get("text") or "").strip()
        if (result or {}).get("error") or not raw:
            return None, {"reason": "semantic_repair_no_output"}
        try:
            repaired_args = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return None, {"reason": "semantic_repair_invalid_json"}
        if (
            isinstance(repaired_args, dict)
            and repaired_args.get("name") == "fill_slot"
            and isinstance(repaired_args.get("arguments"), dict)
        ):
            repaired_args = repaired_args["arguments"]
        if not isinstance(repaired_args, dict) or not repaired_args.get("action"):
            return None, {"reason": "semantic_repair_invalid_shape"}
        clean_args = {k: v for k, v in repaired_args.items() if v not in (None, "")}
        return (
            {"name": "fill_slot", "arguments": clean_args},
            {"reason": "answered_flag_action_mismatch"},
        )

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

    def _strip_pending_question_restatements(
        self, text: str, pending_question: str
    ) -> str:
        """Remove sentences that restate the PENDING survey question from a
        side-turn reply, keeping everything else, including the model's own
        social questions ("How about you?"). Replaces the old blanket
        strip-all-questions rule, which deleted the human parts of the reply
        along with the pressure re-ask."""
        t = (text or "").strip()
        if not t or not (pending_question or "").strip():
            return t
        parts = re.findall(r"[^.!?\u00bf]*[.!?]+|\S[^.!?\u00bf]*$", t)
        parts = [p.strip() for p in parts if p.strip()]
        if not parts:
            return t
        kept = [
            s
            for s in parts
            if not (
                ("?" in s or "\u00bf" in s)
                and (
                    _contains_verbatim_question(s, pending_question)
                    or _contains_verbatim_question(pending_question, s)
                    or _sentence_overlaps_prompt(s, pending_question)
                )
            )
        ]
        return " ".join(kept).strip()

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
            "Got it.",
            "Thanks.",
            "That makes sense.",
            "Gotcha.",
            "Cool.",
            "Okay.",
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

    def _inline_answer_system_prompt(
        self,
        lang: str,
        *,
        verified_answer: str = "",
    ) -> str:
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
        grounded_answer = re.sub(r"\s+", " ", (verified_answer or "").strip())
        if lang == "es":
            details = (
                self.persona.get("what_the_district_does_short_es")
                or self.persona.get("purpose_es")
                or ""
            ).strip()
            facts = f"Sobre {org}: {details}" if details else f"Organización: {org}."
            verified = (
                f"\nRESPUESTA VERIFICADA PARA ESTE MENSAJE: {grounded_answer}\n"
                "Conserva todos sus hechos y limitaciones; puedes expresarla con naturalidad, "
                "pero no la contradigas ni agregues detalles.\n"
                if grounded_answer
                else ""
            )
            return (
                f"Eres {name}, asistente automatizado de encuesta por chat de {org}; no eres una persona. {facts}\n\n"
                f"{verified}"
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
        military_scope = str(
            self.persona.get(
                "military_connection_scope_es"
                if lang.startswith("es")
                else "military_connection_scope_en"
            )
            or ""
        ).strip()
        selling = self.persona.get("is_selling_anything")
        fact_parts = [f"About {org}: {details}" if details else f"Organization: {org}."]
        if incentive:
            fact_parts.append(f"Incentive: {incentive}")
        if military_scope:
            fact_parts.append(f"Military-service scope: {military_scope}")
        if selling is not None:
            fact_parts.append(f"Selling anything: {'no' if selling is False else 'yes'}")
        facts = " ".join(fact_parts)
        verified = (
            f"\nVERIFIED ANSWER FOR THIS MESSAGE: {grounded_answer}\n"
            "Preserve every factual qualification in that answer. You may phrase it naturally, "
            "but do not contradict it, weaken it, or add details.\n"
            if grounded_answer
            else ""
        )
        return (
            f"You are {name}, a warm automated text-chat survey assistant for {org}, not a human. {facts}\n\n"
            f"{verified}"
            "The participant asked a side question or made a comment. Use the recent "
            "conversation and reply in ONE short chat sentence that sounds like a real "
            "person, natural and professional, with no em dashes or jargon. If it's small "
            "talk, reciprocate briefly. For a harmless, "
            "low-risk general question, answer briefly from reliable general knowledge. "
            "If it's about the organization or survey, use only the facts above and "
            "plainly say when a requested detail is unavailable. Do not guess about "
            "current events, medical, legal, financial, or other high-stakes matters. "
            "Do NOT ask a question, repeat the survey question, or re-introduce yourself. "
            "Reply with just the sentence."
        )

    async def _compose_inline_answer(
        self,
        user_text: str,
        *,
        verified_answer: str = "",
    ) -> str:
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
        system_prompt = self._inline_answer_system_prompt(
            lang,
            verified_answer=verified_answer,
        )
        if self._llm_budget_exhausted(2.0):
            logger.info(
                "[agent] skipping inline-answer compose - per-turn LLM budget "
                "spent session_id=%s",
                self.state.session_id,
            )
            return ""
        try:
            recent_context: list[dict[str, str]] = []
            # Include enough of the thread to resolve references such as "that",
            # "the previous question", and corrections made several turns ago.
            # This remains bounded so a long survey does not swamp the response.
            for entry in self.state.history[-24:]:
                content = str(entry.get("content") or "").strip()
                if not content:
                    continue
                role = "assistant" if entry.get("role") == "assistant" else "user"
                recent_context.append(
                    {"role": role, "content": content[:_MAX_TURN_CHARS_FOR_LLM]}
                )
            if not recent_context or not (
                recent_context[-1]["role"] == "user"
                and recent_context[-1]["content"].strip() == q
            ):
                recent_context.append({"role": "user", "content": q})

            result = await asyncio.wait_for(
                self.llm.chat_blocking(
                    messages=[{"role": "system", "content": system_prompt}]
                    + recent_context,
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
        """Return verified grounding for common survey questions.

        The wording is both a factual anchor for LLM-composed conversational
        replies and a deterministic fallback if the model is unavailable. It
        prevents questions such as "why do you need my ZIP?" from being answered
        with invented policy or from silently advancing the survey.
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

        # Screening rationale takes priority over the generic survey-purpose
        # answer. A question such as "why is this only for adults?" must stay
        # on q1_age; it must never be mistaken for an age answer or jump to ZIP.
        if self.state.current_slot == "q1_age" and re.search(
            r"\b(?:why|what\s+for|how\s+come|reason)\b",
            text,
        ):
            return (
                "Es solo una verificación de elegibilidad, solo recopilamos respuestas de adultos."
                if lang.startswith("es")
                else "Just an eligibility check, we only collect survey responses from adults."
            )

        if self.state.current_slot == "q3_familiar_with_district" and (
            re.search(r"\b(?:what'?s the point|why|how come)\b", text)
            and re.search(
                r"\b(?:just|already)\b.*\b(?:told|gave|provided|explained|information|info)\b",
                text,
            )
        ):
            return (
                "La pregunta se refiere a si conocía al Distrito antes de esta conversación, "
                "por lo que la información que acabo de compartir no cambia su conocimiento previo."
                if lang.startswith("es")
                else (
                    "That question refers to whether you knew about the District before this "
                    "conversation, so the information I just shared does not change your prior awareness."
                )
            )

        about_survey = bool(
            re.search(
                r"\b(what'?s? (it|this|the survey) about|what is (it|this) about|"
                r"what(?:'s|s| is) this(?: survey)?$|"
                r"why (the |this )?survey|purpose|de que (se trata|trata)|"
                r"de qué (se trata|trata)|para que es|para qué es)\b",
                text,
            )
            # A bare "why" / "what for" right at the consent ask is the same
            # question: why should I agree to this survey / what is it for.
            or (
                self.state.current_slot == "consent"
                and re.search(r"\b(?:why|what\s+for|how\s+come|por qué|para qué)\b", text)
            )
        )
        if about_survey:
            purpose = str(
                self.persona.get("purpose_es" if lang.startswith("es") else "purpose")
                or self.persona.get("purpose")
                or ""
            ).strip()
            if purpose:
                purpose_text = re.sub(
                    r"^(?:to|para)\s+", "", purpose, flags=re.IGNORECASE
                ).strip()
                return (
                    f"Es para {purpose_text}."
                    if lang.startswith("es")
                    else f"It's a short community survey to {purpose_text}."
                )

        asks_for_information = bool(
            re.search(
                r"\b(?:give|send|show|tell)\s+me\b.*"
                r"\b(?:info|information|details?|breakdown)\b",
                text,
            )
        )
        asks_about_direct_aid = not asks_for_information and bool(
            re.search(
                r"\b(?:do|does|can|will)\s+(?:you|y['’]?all|the district|it)\b.*"
                r"\b(?:give|provide|offer|hand out|distribute)\b.*"
                r"\b(?:free\s+)?(?:food|meals?|clothes?|clothing|money|cash|financial aid|supplies)\b|"
                r"\b(?:free\s+)?(?:food|meals?|clothes?|clothing|money|cash|financial aid)\b.*"
                r"\b(?:veterans?|community|families)\b",
                text,
            )
        )
        if asks_about_direct_aid:
            if lang.startswith("es"):
                return (
                    "La información disponible no confirma que el Distrito entregue "
                    "comida, ropa o dinero directamente; solo puedo confirmar que opera "
                    "instalaciones conmemorativas y organiza programas comunitarios."
                )
            return (
                "The information available to me does not confirm that the District "
                "provides free food, clothing, or direct cash assistance; I can only "
                "confirm that it operates memorial facilities and hosts community programs."
            )

        about_district = bool(
            re.search(
                r"\b(what(?:'s|s| is) (that|it|the district)|"
                r"what does (it|the district) do|"
                r"is (?:it|the district) (?:a|an|some kind of) [a-z][a-z -]{1,40}|"
                r"does (it|the district) (?:like )?(help|assist|support)|"
                r"do y(?:ou|['’]?all) (?:like )?(help|assist|support)|"
                r"tell me (more )?about (it|the district))\b",
                text,
            )
        )
        if about_district:
            asks_about_veteran_support = bool(
                re.search(r"\b(?:help|assist|support)\b.*\bveterans?\b", text)
            )
            if asks_about_veteran_support:
                return (
                    "El Distrito honra y apoya a los veteranos mediante programas, eventos "
                    "e iniciativas comunitarias relacionadas con el servicio militar."
                    if lang.startswith("es")
                    else (
                        "Yes. The District supports and honors veterans through programs, "
                        "events, and community activities related to military service."
                    )
                )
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
                "Buena pregunta, solo ayuda a confirmar que los comentarios son locales. Solo necesito el código postal de cinco dígitos, no tu domicilio."
                if lang.startswith("es")
                else "Fair question, it just helps confirm the feedback is local. I only need the five-digit ZIP code, not your address."
            )

        if self.state.current_slot in {"q7_dollars_aware", "q7_dollars_unaware"} and re.search(
            r"\b(?:more\s+info(?:rmation)?|explain|tell\s+me|how|what)\b.*"
            r"\b(?:money|funds?|fundings?|fudnings?|public\s+dollars?|budget|spend|use)\b|"
            r"\b(?:money|funds?|fundings?|fudnings?|public\s+dollars?|budget)\b.*"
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
                "Public funds support the Veterans Memorial Building and Heritage Center, "
                "community events, veteran-honoring activities, local programs, and meetings. "
                "I don't have a detailed line-item breakdown."
            )

        # A question about whether military service must be U.S. or could be
        # from another country can surface at q10 or later (e.g. after the
        # participant deferred q10), so this scope answer is not gated to a
        # single slot. It must be an actual QUESTION about scope, though: a
        # participant restating their situation ("well, I told you my cousin is
        # in the Indian military") is telling us their answer context, and
        # replacing the LLM's contextual reply with this canned scope line
        # produced a verbatim-repeat loop that ended a whole session.
        asks_military_scope = (
            bool(
                re.search(r"\b(?:military|armed forces|veterans?|service member)\b", text)
            )
            and bool(
                re.search(
                    r"\b(?:u\.?\s*s\.?|u\.?\s*s\.?a\.?|united states|america|american|"
                    r"abroad|overseas|another country|other countr(?:y|ies)|foreign|"
                    r"india|indian|british|mexican|canadian|filipino|only)\b",
                    text,
                )
            )
            and bool(
                re.search(
                    r"\?|\b(?:does|would|will|can) (?:that|this|it) (?:work|count)|"
                    r"\b(?:counts?|qualif(?:y|ies)|includes?|eligible|allowed)\b|"
                    r"\bis it only\b|\bor does\b|\bor only\b",
                    text,
                )
            )
        )
        if asks_military_scope:
            scope = str(
                self.persona.get(
                    "military_connection_scope_es"
                    if lang.startswith("es")
                    else "military_connection_scope_en"
                )
                or ""
            ).strip()
            if scope:
                return scope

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
        reask = f"{bridge}{short_question}".strip()
        return self._ensure_closed_options(reask, active_slot, self.language)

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
                "Would you like to continue with the survey, yes or no?",
                "Okay to keep going, yes or no?",
            ],
            [
                "¿Le gustaría continuar con la encuesta: sí o no?",
                "¿Podemos continuar con la encuesta: sí o no?",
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
                "I might have missed that, can you rephrase?",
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
                    f"Yes, it's a short survey for {org} about {purpose_en}. "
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
        """Structurally validate an explicit LLM-proposed slot value.

        This function normalizes model formatting and enforces configured
        types/options, screening gates, and survey order. It never interprets
        ``user_text`` and never replaces the model's value with one derived by
        Python. Open-text values also come from the LLM explicitly.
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
            if consent_answer not in {"yes", "no"}:
                out["reason"] = "invalid_consent_value"
                return out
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
            # The LLM owns interpretation and supplies the open-text value.
            # The runtime only checks that the model returned a non-empty value;
            # it never substitutes raw participant text into the slot.
            candidate_text = str(value or "").strip()
            if not candidate_text:
                out["reason"] = "empty_open_text"
                return out
            coerced = _coerce_slot_value(candidate_text, slot=slot, config=self.state.config)
        else:
            coerced = _coerce_slot_value(_normalise_value(value), slot=slot, config=self.state.config)

        if coerced is None:
            out["reason"] = "invalid_slot_value"
            return out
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

        # Q4 is deliberately an unaided-awareness question. If a participant
        # says they were unfamiliar and asks what the District is (or guesses
        # that it is a store, mall, zoo, etc.), Sam answers that side question.
        # Asking Q4 immediately afterward would no longer measure unaided
        # awareness because Sam has supplied the answer. Preserve Q4 as
        # unanswered and make it ineligible for this branch.
        decision_args = dict((stage2_tool_call or {}).get("arguments") or {})
        explained_district_before_q4 = bool(
            target_slot == "q3_familiar_with_district"
            and normalized in {"no", "not_sure"}
            and (
                (
                    decision_args.get("also_asked_question") is True
                    and self._known_fact_answer_for_question(user_text or "")
                )
                # The explanation may also have landed on an EARLIER turn
                # ("is it a mall?" or a "why" at q3 that triggered the context
                # paragraph) or inside the reply being emitted right now.
                # Asking "what do you think it does?" after any of those just
                # makes the participant repeat our own words back.
                or self._district_explained_in_history(
                    str(decision_args.get("reply_text") or "")
                )
            )
        )
        if explained_district_before_q4:
            self.state.branch_facts["district_explained_before_q4"] = True
            session_store.add_note(
                sid,
                "q4 unaided-awareness prompt skipped because the District was explained while answering q3",
            )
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
        if explained_district_before_q4:
            runtime_next_slot, runtime_next_question = self._predict_next_after_slot_fill(
                target_slot, normalized
            )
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
        if self._explicit_end_session_request(text):
            bye = (
                "Entendido, he terminado la encuesta. Gracias por tu tiempo."
                if (self.language or "en").lower().startswith("es")
                else "Understood, I've ended the survey. Thanks for your time."
            )
            async for clause in self._emit_and_end(bye, status="declined_mid_survey"):
                yield clause
            return

        # Identity questions ("are you a bot?", "which llm are you") go through
        # the LLM like any other conversational turn: the system prompt mandates
        # a plain, truthful disclosure and forbids sharing internal model
        # details, and _participant_facing_text guards against any "I'm a real
        # person" slip. The old deterministic short-circuit produced the same
        # canned sentence every time and never folded the conversation back in
        # naturally, which is exactly the robotic texture we are removing.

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
            # Navigation itself remains state-safe, but the participant's whole
            # message still goes through the LLM. That lets "go back and explain
            # the funding so I can answer" receive an explanation instead of a
            # mechanical replay of the previous prompt.
            session_store.log_event(
                self.state.session_id,
                "parse",
                mode="navigation_then_llm",
                slot=self.state.current_slot,
                user_text=text,
            )

        # Every meaningful participant message now goes through the main LLM
        # decision. Python may validate the returned value and protect survey
        # order, but it never derives a slot value from raw participant text.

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
        # Thinking mode is ON for the first decision attempt: the model
        # reasons about the participant's meaning before the grammar-
        # constrained fill_slot JSON (requires vLLM --reasoning-parser qwen3
        # so the <think> block lands in reasoning_content, not content).
        # A long reasoning chain can overrun max_tokens and truncate the
        # JSON (finish_reason=length / json_decode_error). That is NOT a
        # hard backend failure, so before counting it as one we retry the
        # SAME request once with thinking disabled - a fast direct pass
        # that practically always produces a parsable decision. Without
        # this, two chatty "why?" turns in a row could hit the
        # consecutive-error breaker and end the survey at a gate slot.
        decision_attempts: list[dict[str, Any]] = [
            {"disable_thinking": False, "max_tokens": 1280},
            {"disable_thinking": True, "max_tokens": 384},
        ]
        result: dict[str, Any] = {}
        for attempt_idx, attempt_cfg in enumerate(decision_attempts):
            if attempt_idx > 0:
                overran = (
                    tool_call is None
                    and (result or {}).get("finish_reason") == "length"
                )
                if not (had_error or overran):
                    break
                if self._llm_budget_exhausted(6.0):
                    break
                logger.warning(
                    "[agent] thinking decision unusable (%s) - retrying without "
                    "thinking session_id=%s",
                    had_error or "finish_reason=length",
                    self.state.session_id,
                )
                had_error = None
            try:
                result = await asyncio.wait_for(
                    self.llm.chat_blocking(
                        messages=messages,
                        max_tokens=int(attempt_cfg["max_tokens"]),
                        # Keep a midpoint: enough variation to avoid repetitive
                        # robotic wording, but not so high that tool-invocation
                        # slot/action quality drifts on mixed answer+question turns.
                        temperature=0.62,
                        top_p=0.93,
                        presence_penalty=0.22,
                        disable_thinking=bool(attempt_cfg["disable_thinking"]),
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
            latency_ms += int(result.get("latency_ms") or 0)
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
                async for clause in self._handle_stuck_slot(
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
            async for clause in self._emit_recovery_prompt(
                intent="llm_empty", prefer_state_prompt=True
            ):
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
            semantic_repair, semantic_repair_meta = (
                await self._repair_semantically_inconsistent_decision(
                    tool_call=tool_call,
                    messages=messages,
                    active_slot=self.state.current_slot,
                )
            )
            if semantic_repair is not None:
                logger.warning(
                    "[agent] repaired self-contradictory LLM decision session_id=%s "
                    "old_action=%r new_action=%r slot=%r value=%r",
                    self.state.session_id,
                    _tool_action_from_payload(tool_call),
                    _tool_action_from_payload(semantic_repair),
                    (semantic_repair.get("arguments") or {}).get("slot_id"),
                    (semantic_repair.get("arguments") or {}).get("value"),
                )
                session_store.log_event(
                    self.state.session_id,
                    "parse",
                    mode="stage2_semantic_decision_repaired",
                    reason=semantic_repair_meta.get("reason"),
                    old_action=_tool_action_from_payload(tool_call),
                    new_action=_tool_action_from_payload(semantic_repair),
                    value=(semantic_repair.get("arguments") or {}).get("value"),
                )
                tool_call = semantic_repair
            tool_action = _tool_action_from_payload(tool_call)
            tc_args = tool_call.get("arguments") or {}

            # Fast path: action="wait" means the agent decided the participant
            # is thinking/pausing and we should stay silent. We do not
            # speak, do not run validation, do not run follow-up. The
            # participant continues to own the floor.
            if tool_action == "wait":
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
                # The LLM explicitly chose not to fill a slot.
                return

            # Snapshot the slot context BEFORE _apply_tool_call mutates state.
            pre_action_slot = self.state.current_slot
            pre_action_question = self._current_slot_question_text()
            pre_action_language = self.language

            # Deterministic normalization first: a conversational action that
            # carries a value is unambiguous to resolve, so handle it in Python
            # rather than spending a second LLM "repair" round-trip that can
            # (and did) mis-apply the model's answer text as a slot value and
            # loop instead of answering the participant's question.
            deterministic_norm = self._normalize_conversational_action_value(
                tool_call, pre_action_slot
            )
            if deterministic_norm is not None:
                logger.info(
                    "[agent] normalized conversational-action value  session_id=%s "
                    "old_action=%r old_value=%r new_action=%r new_value=%r",
                    self.state.session_id,
                    tool_action,
                    tc_args.get("value"),
                    _tool_action_from_payload(deterministic_norm),
                    (deterministic_norm.get("arguments") or {}).get("value"),
                )
                session_store.log_event(
                    self.state.session_id,
                    "parse",
                    mode="stage2_conversational_value_normalized",
                    old_action=tool_action,
                    old_value=tc_args.get("value"),
                    new_action=_tool_action_from_payload(deterministic_norm),
                )
                tool_call = deterministic_norm
                tool_action = _tool_action_from_payload(tool_call)
                tc_args = tool_call.get("arguments") or {}
                repaired_tool_call, repair_meta = None, {}
            else:
                # Structural repair: if the LLM put a value on a conversational
                # action we could not resolve deterministically, ask the LLM to
                # either emit a proper answer action or discard its own value.
                # Python never supplies a replacement.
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
                # A re-asked question about the bot itself ("what are you",
                # "i asked who you are") is answered again, patiently, even
                # if the wording repeats. Suppressing it produced the "Hey!
                # English or Spanish?" dodge that ignores the participant.
                and not self._asks_about_bot_itself(text)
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
                max_reasks = self._reask_cap_for_slot(pre_action_slot)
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
                    async for clause in self._handle_stuck_slot(
                        pre_action_slot, turn_id
                    ):
                        yield clause
                    return
                # The model was about to repeat itself word-for-word (usually
                # because the participant said the same kind of thing again).
                # A person would answer AGAIN in different words, not ignore
                # the message and restate the survey question, so re-compose
                # WITH the conversation so the reply actually engages.
                short_reask = await self._compose_varied_reply_after_repeat(
                    user_text=text,
                    pre_action_question=pre_action_question,
                )
                if not short_reask:
                    short_reask = await self._compose_recovery_via_llm(
                        action=(
                            "answer_user_question"
                            if tool_action == "answer_user_question"
                            else "clarify"
                        ),
                        pre_action_slot=pre_action_slot,
                        pre_action_question=pre_action_question,
                        user_text=text,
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
            if (apply_result or {}).get("held_open_text"):
                # The apply step downgraded an open_text joke/ambiguous "answer"
                # to a non-advancing conversational turn. Sync tool_action so the
                # emission logic below does NOT treat it as an accepted answer and
                # strip the intent-check question ("What should I put down?").
                tool_action = "answer_user_question"
                _hold_reply = str((apply_result or {}).get("open_text_hold_reply") or "").strip()
                if _hold_reply:
                    # Model's reply wasn't a confirmation ask: replace it with a
                    # deterministic one so we never imply we recorded the joke.
                    tool_reply = _hold_reply
                    participant_facing_text = _hold_reply
                    reply_source = "open_text_hold"
            self._update_reask_counter(pre_action_slot, apply_result)
            # Runtime re-ask cap: if the participant has been stuck on the same
            # question for too many non-advancing turns, stop looping. We
            # break the loop deterministically (the LLM owns the wording
            # everywhere else, but here we MUST guarantee forward progress so
            # a single unanswerable question can never trap the whole request).
            max_reasks = self._reask_cap_for_slot(pre_action_slot)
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
                async for clause in self._handle_stuck_slot(
                    pre_action_slot, turn_id
                ):
                    yield clause
                return
            answer_apply_ok = (
                tool_action == "answer"
                and bool((apply_result or {}).get("applied"))
            )
            accepted_skip = (
                tool_action == "ask_next"
                and bool((apply_result or {}).get("applied"))
            )
            allowed_next_question = (
                str((apply_result or {}).get("next_question") or "").strip()
                if answer_apply_ok or accepted_skip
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
                if answer_apply_ok or accepted_skip:
                    text_out = self._strip_wrong_configured_questions_from_text(
                        text_out,
                        allowed_next_question,
                    )
                    text_out = self._strip_unapproved_question_sentences(
                        text_out,
                        allowed_next_question,
                    )
                elif tool_action in SurveyAgent._REASK_AFTER_CONVERSATIONAL:
                    # A conversational action stays on the active slot. Strip
                    # questions about the WRONG slot and restatements of the
                    # PENDING question (answering a side question then
                    # immediately re-reading the survey question at them is
                    # the pressure loop participants hate). The model's other
                    # questions are KEPT: social reciprocation ("How about
                    # you?") is exactly what a human does, and deleting it is
                    # what made side turns end in dead, question-less bubbles
                    # ("I'm good, thanks!" with the participant left hanging).
                    text_out = self._strip_wrong_configured_questions_from_text(
                        text_out,
                        pre_action_question,
                    )
                    if self._reply_asks_wrong_slot_topic(text_out, pre_action_slot):
                        logger.warning(
                            "[state_guard] stripped wrong-slot question session_id=%s "
                            "active_slot=%r action=%r reply=%r",
                            self.state.session_id,
                            pre_action_slot,
                            tool_action,
                            text_out[:220],
                        )
                        text_out = self._strip_question_sentences(text_out)
                    if tool_action in {"answer_user_question", "clarify"}:
                        text_out = self._strip_pending_question_restatements(
                            text_out, pre_action_question
                        )
                        # If the model produced ONLY a re-ask and we have a
                        # verified grounded fact for what the participant
                        # asked, answer with the fact rather than nothing.
                        if not text_out.strip():
                            text_out = self._known_fact_answer_for_question(text)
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
                tool_action in {"screen_out", "end_session", "ask_next"}
                and apply_result is not None
                and not bool(apply_result.get("applied"))
            ):
                # A terminal action or unrequested skip was rejected by the
                # runtime. Its reply_text describes a transition that did not
                # happen, so it must never be shown while state remains on the
                # pending slot. The runtime follow-up restores the correct prompt.
                logger.info(
                    "[agent] suppressed rejected transition reply_text "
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
                screen_out_message = self._screen_out_message(self.state.final_status)
                if terminal_turn and screen_out_message:
                    tool_reply_safe = screen_out_message
                    advance_ack_fuse = None
                elif terminal_turn and pre_action_slot == "closeout_link_request":
                    closing = (
                        "Great, we'll send you the link. Thanks for your time!"
                        if self.state.slots.get("closeout_link_request") == "yes"
                        else "Thanks for your time!"
                    )
                    # Completing the final slot must not erase a side question
                    # asked in the same message. Preserve the LLM's substantive
                    # answer (or compose one from verified facts) before closing.
                    side_answer = ""
                    if self._text_has_question(text):
                        side_answer = self._substantive_side_answer_from_reply(
                            tool_reply_safe,
                            text,
                        )
                        if not side_answer:
                            side_answer = self._known_fact_answer_for_question(text)
                        if not side_answer:
                            side_answer = await self._compose_inline_answer(text)
                        side_answer = self._trim_to_brief(
                            self._strip_question_sentences(side_answer),
                            max_sentences=2,
                        )
                    tool_reply_safe = (
                        f"{side_answer} {closing}".strip()
                        if side_answer
                        else closing
                    )
                    advance_ack_fuse = None
                elif terminal_turn:
                    tool_reply_safe = self._strip_question_sentences(tool_reply_safe)
                    tool_reply_safe = self._trim_to_brief(tool_reply_safe, max_sentences=2)
                    advance_ack_fuse = None
                elif answer_apply_ok and pre_action_slot in {"language_pick", "consent"}:
                    # Gate QUESTIONS are runtime-owned (the consent text must be
                    # verbatim), but the model's own reaction to what the
                    # participant said is kept: replacing it with a stock "Okay."
                    # flattened every gate turn into the same robotic beat. We
                    # only strip question sentences (the runtime appends the
                    # exact configured prompt itself) and keep a side answer if
                    # the participant asked something alongside the gate answer.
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
                        own_reaction = self._strip_question_sentences(tool_reply_safe)
                        own_reaction = self._trim_to_brief(own_reaction, max_sentences=2)
                        tool_reply_safe = (
                            self._vary_move_forward_ack(own_reaction, self.language)
                            if own_reaction.strip()
                            else self._vary_move_forward_ack(
                                "Okay." if self.language == "en" else "Bien.",
                                self.language,
                            )
                        )
                    advance_ack_fuse = self._fuse_lead_in(
                        tool_reply_safe,
                        allowed_next_question,
                        self.language,
                    )
                if terminal_turn:
                    pass
                elif tool_action in {"answer", "consent_yes", "consent_no"}:
                    if advance_ack_fuse:
                        pass
                    elif (
                        self._slot_requires_exact_prompt(
                            str((apply_result or {}).get("next_slot") or "").strip()
                        )
                        and not self._text_has_question(text)
                    ):
                        # Option-bearing prompts are runtime-owned. Preserve any
                        # useful acknowledgement, remove the model's paraphrased
                        # question, and let the follow-up emit the exact configured
                        # wording with every response option intact.
                        tool_reply_safe = self._strip_question_sentences(tool_reply_safe)
                        advance_ack_fuse = self._fuse_lead_in(
                            tool_reply_safe, allowed_next_question, self.language
                        )
                        tool_reply_safe = advance_ack_fuse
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
                        "deflect_unrelated",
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
                # One-time framing CONTEXT for the slot we just advanced into
                # (e.g. explaining what the District is to someone who said they
                # are not familiar with it). The question references "that
                # context", so it must actually be stated - verbatim and first.
                # We prepend it here rather than routing it through the follow-up
                # question-composer, which would turn the statement into a
                # question. When the model already stated the context itself we
                # only mark it played so it is never repeated.
                if answer_apply_ok and tool_reply_safe:
                    _ctx = self._pending_prefix_text(self.state.current_slot)
                    if _ctx:
                        self._consume_current_slot_prefix()
                        if not self._reply_states_prefix_context(tool_reply_safe, _ctx):
                            # A reaction stranded between the context and the
                            # question ("...honoring military service. Got it.
                            # Based only on...") reads broken; drop a stock ack
                            # or a repeat of the previous turn's opener before
                            # prepending the context.
                            _ack = _LEADING_ACK_SENTENCE_RE.match(tool_reply_safe)
                            if _ack:
                                tool_reply_safe = tool_reply_safe[_ack.end():].lstrip()
                            else:
                                _first = re.match(r"[^.!?]*[.!?]+", tool_reply_safe)
                                _prev_line = next(
                                    (
                                        turn.get("content") or ""
                                        for turn in reversed(self.state.history)
                                        if turn.get("role") == "assistant"
                                    ),
                                    "",
                                )
                                _pf = re.match(r"[^.!?]*[.!?]+", _prev_line.strip())
                                if (
                                    _first
                                    and _pf
                                    and re.sub(r"[^a-z]+", "", _first.group(0).lower())
                                    == re.sub(r"[^a-z]+", "", _pf.group(0).lower())
                                ):
                                    tool_reply_safe = tool_reply_safe[_first.end():].lstrip()
                            tool_reply_safe = self._participant_facing_text(
                                f"{_ctx} {tool_reply_safe}".strip()
                            )
                            advance_ack_fuse = None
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
                            "No worries, seems like now's not the best time. Feel free to pick this back up whenever you're ready. Take care.",
                            "All good, I'll leave this here for now. You can come back to it anytime. Have a good one.",
                            "No problem, we can finish whenever works for you. Take care.",
                        ],
                        [
                            "No hay problema, parece que no es buen momento. Puede retomar esto cuando quiera. Que esté bien.",
                            "Todo bien, lo dejo aquí por ahora. Puede continuar cuando guste. Que tenga buen día.",
                            "Sin problema, podemos terminar cuando le convenga. Cuídese.",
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
                        "Looks like you stepped away, so I'll leave this here. Feel free to pick it back up anytime. Take care.",
                        "No worries, seems like you're busy. You can come back to this whenever you're ready. Have a good day.",
                        "I'll pause here for now. Feel free to continue whenever works for you. Take care.",
                    ],
                    [
                        "Parece que se ausentó, así que lo dejo aquí. Puede retomarlo cuando quiera. Que esté bien.",
                        "No hay problema, parece que está ocupado. Puede continuar cuando quiera. Que tenga buen día.",
                        "Lo dejo en pausa por ahora. Puede seguir cuando le convenga. Cuídese.",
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
        # This is a TEXT chat: the pending question is already the last bubble
        # on the participant's screen, so restating it verbatim in every nudge
        # reads as spam ("...ZIP code? ...ZIP code? ...ZIP code?"). A short,
        # human check-in is all a nudge should be.
        if self.state.dead_air_pokes <= 1:
            en = [
                "Still there? No rush at all.",
                "Take your time, just checking you're still with me.",
                "No rush, whenever you're ready.",
            ]
            es = [
                "¿Sigue ahí? Sin prisa.",
                "Tómese su tiempo, solo confirmo que sigue conmigo.",
                "Sin prisa, cuando pueda.",
            ]
        else:
            en = [
                "I'll leave this here, just pick it back up whenever you're ready.",
                "No pressure, this will be here when you get a sec.",
            ]
            es = [
                "Lo dejo por aquí, retómelo cuando pueda.",
                "Sin presión, aquí estará cuando tenga un momento.",
            ]
        return self._natural_pick(en, es)

    async def force_end(self, status: str, error: Optional[str] = None) -> None:
        self.state.is_done = True
        self.state.final_status = status
        self.state.final_error = error
        session_store.finish_session(self.state.session_id, status=status, error=error)

    def _screen_out_message(self, status: Optional[str]) -> str:
        """Clear participant-facing explanation for eligibility screen-outs."""
        spanish = (self.language or "en").lower().startswith("es")
        if status == "screened_out_zip":
            return (
                "Ese código postal está fuera del área de servicio del Distrito Conmemorativo "
                "de Veteranos de Clovis, por lo que no podemos continuar con esta encuesta. "
                "Gracias por su tiempo."
                if spanish
                else (
                    "That ZIP code is outside the Clovis Veterans Memorial District service "
                    "area, so we can't continue with this survey. Thanks for your time."
                )
            )
        if status == "screened_out_boundary":
            return (
                "Según esa respuesta, su domicilio está fuera del área de servicio de esta "
                "encuesta, por lo que no podemos continuar. Gracias por su tiempo."
                if spanish
                else (
                    "Based on that answer, your home is outside this survey's service area, "
                    "so we can't continue. Thanks for your time."
                )
            )
        if status in {"screened_out_age", "age_refused"}:
            return (
                "Esta encuesta está limitada a adultos de 18 años o más, por lo que no podemos "
                "continuar. Gracias por su tiempo."
                if spanish
                else (
                    "This survey is limited to adults age 18 or older, so we can't continue. "
                    "Thanks for your time."
                )
            )
        return ""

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
            "verified_answer_for_latest_question": (
                self._known_fact_answer_for_question(latest_user) or None
            ),
            "answered_count": answered_count,
            "total_slots": len(slots_cfg),
            "slots_filled": {k: v for k, v in self.state.slots.items() if v is not None},
            "branch_facts": self.state.branch_facts,
            "times_reasked_current_slot": self.state.times_reasked_current_slot,
            "pending_decline_confirmation": self.state.pending_decline_confirmation,
            "pending_unclear_continue_confirmation": self.state.pending_unclear_continue_confirmation,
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
            "- Resolve each semantic part of the latest message against the current question and "
            "the full thread (its meaning, whether it answers or corrects the current slot, any "
            "side question or concern, what references like 'that' or 'it' point to) and capture "
            "that in intent_summary. Respond to every meaningful part of the message; never answer "
            "only its first or last clause, and never ignore a direct question just to repeat the "
            "survey question.\n"
            "- Do not use clarify merely because wording is informal, misspelled, or indirect; if "
            "one interpretation clearly fits, act on it. Clarify once only when two plausible "
            "meanings would store different answers.\n"
            "- If answered_current_question=true, use action=answer with slot_id=current_slot and "
            "the explicit normalized value; the runtime advances the survey by itself.\n"
            "- If verified_answer_for_latest_question is present, use it as the factual basis for "
            "your reply.\n"
            "- Respect slots_filled: never re-ask an answered question; continue from current_slot.\n\n"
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
        if bool((apply_result or {}).get("held_open_text")):
            # We are holding an open-ended candidate and explicitly waiting for
            # the participant to confirm it or give a real answer. That is a
            # deliberate confirmation wait, not a stalled slot, so it must NOT
            # count toward the stuck-slot cap - otherwise the slot gets skipped
            # before they can say "yes, record that".
            self.state.reask_tracked_slot = pre_action_slot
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
        """End a stuck session without fabricating or skipping a slot value."""
        self.state.times_reasked_current_slot = 0
        self.state.reask_tracked_slot = None
        session_store.add_note(
            self.state.session_id,
            f"session ended on slot {slot_id} after repeated processing failures; no slot value recorded",
        )
        bye = (
            "Lo siento, estoy teniendo problemas para procesar esto correctamente. "
            "Terminaré la encuesta aquí sin registrar una respuesta a esta pregunta."
            if (self.language or "en").lower().startswith("es")
            else "I'm sorry, but I'm having trouble processing this correctly. "
            "I'll end the survey here without recording an answer to this question."
        )
        async for clause in self._emit_and_end(bye, status="incomplete"):
            yield clause
        return

    def _is_open_text_slot(self, slot_id: Optional[str]) -> bool:
        if not slot_id:
            return False
        slot = self._slot_definition(slot_id)
        if not slot:
            return False
        return str(slot.get("response_type") or "").strip().lower() == "open_text"

    # Phrases the model uses when it is CHECKING the intent of a joke or
    # ambiguous open-ended reply rather than recording a real answer ("I can
    # record that if you mean it, or give me a practical one, what should I put
    # down?"). When a reply like this is present, the open-text answer is NOT
    # settled and the slot must stay pending.
    _OPEN_TEXT_CONFIRM_MARKERS: tuple[str, ...] = (
        "get the joke", "just kidding", "if you mean it", "if you're serious",
        "if you are serious", "mean it seriously", "mean that seriously",
        "record that if", "jot that down if", "put that down if",
        "note that down if", "write that down if", "want me to record",
        "want me to put that", "a more practical", "more practical suggestion",
        "practical one", "practical answer", "what should i put",
        "what should i record", "what should i write", "should i put that down",
        "should i write that down", "should i record that", "or a real one",
        "or a serious one", "or a real suggestion",
    )

    def _reply_is_open_text_confirmation_check(self, reply_text: str) -> bool:
        r = (reply_text or "").lower()
        if "?" not in r:
            return False
        return any(m in r for m in self._OPEN_TEXT_CONFIRM_MARKERS)

    # Obvious joke / off-scope / pop-culture markers for an open-ended
    # suggestion answer. These are NOT recorded as a serious answer without the
    # participant confirming. Category-based (not an exhaustive list of every
    # possible off-topic answer): the LLM handles the long tail, this is the
    # deterministic backstop for the common failure modes.
    _OPEN_TEXT_OFFSCOPE_MARKERS: tuple[str, ...] = (
        "hollywood", "movie", "movies", "film industry", "films",
        "nightclub", "night club", "celebrity", "celebrities",
        "lol", "haha", "haha ", "lmao", "rofl", "joking", "kidding",
        "just kidding", "jk ", " jk", "sarcasm", "sarcastic",
        "adopt cats", "adopting cats", "giving donuts", "give donuts",
        "shooting stuff", "invest in stocks", "buy bitcoin",
    )

    def _classify_open_text_candidate(self, candidate: str, user_text: str) -> str:
        """Classify an open-ended candidate answer before recording it.

        Returns one of: clear_serious_answer, joke_or_sarcasm, off_scope,
        ambiguous, meta_question, unrelated_personal_or_general_question,
        refusal_or_skip. Only clear_serious_answer may fill the slot and
        advance; everything else is HELD for confirmation."""
        cand = re.sub(r"\s+", " ", (candidate or "").strip())
        low = cand.lower()
        if not cand:
            return "ambiguous"
        # Obvious joke / off-scope pop-culture content in the RECORDED value.
        # We deliberately classify the candidate value, not the raw message: a
        # message like "I was joking, maybe create awareness through social
        # media" carries a clean serious value the model already extracted.
        if any(m in low for m in self._OPEN_TEXT_OFFSCOPE_MARKERS):
            return "joke_or_sarcasm"
        # The candidate is an unrelated personal/general question fired back at
        # us rather than a suggestion ("tell me a joke", "do you like dogs?",
        # "what's your favorite food?"). NOTE: a plain '?' is NOT enough - an
        # on-topic theory is often phrased as a question ("does it help
        # veterans in the community?") and MUST still be recorded.
        if re.search(
            r"\b(?:tell me a joke|what do you (?:think|like|do)\b|do you (?:like|have|play|know|enjoy)\b|"
            r"are you (?:real|human|married|single|a robot|an ai)\b|(?:what'?s|what is) your favorite|"
            r"who (?:is|are) (?:the |your )|sing (?:me )?a song|can you sing|"
            r"what music|favorite (?:color|food|movie|song|team))\b",
            low,
        ):
            return "unrelated_personal_or_general_question"
        # Very short hedges that aren't a real suggestion.
        if low in {"idk", "i dont know", "i don't know", "dunno", "nothing", "no idea", "not sure"}:
            # For an open suggestion slot these ARE acceptable ("no idea"), so
            # treat as a clear answer, not a hold.
            return "clear_serious_answer"
        return "clear_serious_answer"

    _OPEN_TEXT_RECORD_CONFIRM_RE = re.compile(
        r"\b(?:record|put|write|note|jot)\b[^.?!]*\b(?:that|it|this|down)\b|"
        r"\b(?:i mean it|i'?m serious|mean (?:it|that) seriously|"
        r"that'?s my answer|that is my answer|keep it|that works|"
        r"go ahead(?:\s+and\s+(?:record|put|write))?)\b",
        re.IGNORECASE,
    )
    _BARE_AFFIRMATION_RE = re.compile(
        r"^(?:yes|yeah|yep|yup|sure|ok|okay|correct|right|do it|"
        r"(?:yes|yeah|yep|yup)(?:\s+(?:please|do|sure|it|that))?)$",
        re.IGNORECASE,
    )

    def _is_open_text_confirmation(self, user_text: str) -> bool:
        """True when the participant is confirming a previously HELD open-text
        candidate should be recorded ("yes record that", "put that down",
        "I mean it", or a short bare "yes")."""
        t = re.sub(r"\s+", " ", (user_text or "").lower()).strip().strip(".!?,")
        if not t:
            return False
        if self._OPEN_TEXT_RECORD_CONFIRM_RE.search(t):
            return True
        return bool(self._BARE_AFFIRMATION_RE.match(t))

    def _reask_cap_for_slot(self, slot_id: Optional[str]) -> int:
        """Open-ended questions have no wrong answer, so we bail out of a loop on
        them much sooner than on a required gate. A participant who won't offer
        thoughts should get moved along, not pressed five more times."""
        if self._is_open_text_slot(slot_id):
            return int(self.limits.get("max_open_text_reasks", 2))
        return int(self.limits.get("max_consecutive_reasks", 5))

    # Slots the survey cannot proceed past without an answer. Everything else
    # (perception ratings, demographics, closeout) is skippable when stuck.
    # NOTE: language_pick is deliberately NOT here - it is a preference with a
    # sane default (English), not a hard gate. When someone stays chatty
    # without explicitly picking, we proceed in the default language instead of
    # discarding the whole survey.
    _REQUIRED_GATE_SLOTS = {"consent", "q1_age", "q2_zip", "q2a_boundary"}

    async def _handle_stuck_slot(
        self, slot_id: Optional[str], turn_id: Optional[int]
    ) -> AsyncIterator[tuple[str, str]]:
        """A slot has stalled past its re-ask cap. A true gate (consent,
        screening) has nothing to fall back to, so only there do we end the
        session. Language defaults to English and moves on; every other
        question is let go like a real interviewer would - ending a
        nearly-finished survey and discarding every collected answer over one
        question is never the right trade."""
        if slot_id == "language_pick":
            async for clause in self._default_language_and_continue(turn_id):
                yield clause
        elif slot_id in self._REQUIRED_GATE_SLOTS:
            async for clause in self._force_progress_after_stuck_slot(slot_id, turn_id):
                yield clause
        else:
            async for clause in self._skip_open_text_and_continue(slot_id, turn_id):
                yield clause

    async def _default_language_and_continue(
        self, turn_id: Optional[int]
    ) -> AsyncIterator[tuple[str, str]]:
        """The participant is engaged but never explicitly said English or
        Spanish (they kept chatting, or the model misread a bare "english").
        Rather than end the survey on a language gate, do what a person would:
        settle on the default language and move straight into consent. This is
        NOT deterministic slot-filling from their text - it is a graceful
        fallback to the survey's default so the conversation never dies here."""
        self.state.times_reasked_current_slot = 0
        self.state.reask_tracked_slot = None
        if not self.state.language_switch_used:
            self.state.language = self.state.language or "en"
            self.state.language_switch_used = True
            session_store.set_language(self.state.session_id, self.state.language)
        session_store.add_note(
            self.state.session_id,
            "language never explicitly chosen; defaulted and continued to consent",
        )
        self._advance_to_next_unfilled()
        consent_q = self._consent_question()
        if consent_q:
            line = self._participant_facing_text(consent_q)
            yield (line, self.language)
            self.state.append_assistant(line)
            session_store.log_turn(
                self.state.session_id,
                "assistant",
                line,
                intent="language_defaulted_to_consent",
            )

    async def _skip_open_text_and_continue(
        self, slot_id: Optional[str], turn_id: Optional[int]
    ) -> AsyncIterator[tuple[str, str]]:
        """The participant keeps circling on a skippable question without
        landing an answer. There's no point pressing further, so rather
        than loop or end the survey we do what a real interviewer would: let
        that one go with a light "no worries" and move on to the next question."""
        self.state.times_reasked_current_slot = 0
        self.state.reask_tracked_slot = None
        session_store.add_note(
            self.state.session_id,
            f"slot {slot_id} left unanswered after repeated non-advancing turns; moved on",
        )
        self._advance_to_next_unfilled()
        if self.state.is_done:
            bye = (
                "Gracias por su tiempo."
                if (self.language or "en").lower().startswith("es")
                else "Thanks for your time!"
            )
            async for clause in self._emit_and_end(
                bye, status=self.state.final_status or "completed"
            ):
                yield clause
            return
        next_question = self._current_slot_question_text()
        lead = self._natural_pick(
            [
                "No worries, we can skip that one.",
                "That's alright, we'll leave that one.",
                "No problem, let's keep going.",
            ],
            [
                "No se preocupe, podemos saltar esa.",
                "Est\u00e1 bien, dejamos esa.",
                "Sin problema, sigamos.",
            ],
        )
        line = f"{lead} {next_question}".strip() if next_question else lead
        line = self._participant_facing_text(line)
        yield (line, self.language)
        self.state.append_assistant(line)
        session_store.log_turn(
            self.state.session_id, "assistant", line, intent="open_text_skipped"
        )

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

        # ------------------------------------------------------------------
        # Open-ended answer gate (deterministic safeguard).
        #
        # An open_text slot must only be filled by a CLEAR SERIOUS answer.
        # Jokes, sarcasm, off-scope pop-culture suggestions, ambiguous replies,
        # and questions-back are HELD (not recorded, no advance) until the
        # participant confirms or gives a clear answer. A previously-held
        # candidate is recorded the moment they confirm ("yes record that").
        # ------------------------------------------------------------------
        if self._is_open_text_slot(s.current_slot):
            pending = s.pending_open_text_candidate if s.pending_open_text_slot == s.current_slot else None
            if pending and self._is_open_text_confirmation(user_text):
                # They confirmed the held candidate: record THAT text and
                # advance, regardless of what the model proposed this turn.
                logger.info(
                    "[agent] open_text held candidate confirmed, recording "
                    "session_id=%s slot=%r candidate=%r",
                    s.session_id, s.current_slot, str(pending)[:80],
                )
                action = "answer"
                slot_id = s.current_slot
                value = pending
                args["action"] = "answer"
                args["slot_id"] = slot_id
                args["value"] = value
                tool_call["arguments"] = args
                s.pending_open_text_candidate = None
                s.pending_open_text_slot = None
            elif action == "answer" and value is not None:
                klass = self._classify_open_text_candidate(str(value), user_text)
                if klass != "clear_serious_answer":
                    logger.info(
                        "[agent] open_text candidate held (%s), not recording "
                        "session_id=%s slot=%r value=%r",
                        klass, s.session_id, s.current_slot, str(value)[:80],
                    )
                    session_store.log_event(
                        s.session_id, "parse", mode="open_text_candidate_held",
                        slot=s.current_slot, classification=klass, user_text=user_text,
                    )
                    s.pending_open_text_candidate = str(value).strip()
                    s.pending_open_text_slot = s.current_slot
                    action = "answer_user_question"
                    args["action"] = action
                    args["value"] = None
                    tool_call["arguments"] = args
                    slot_id = s.current_slot
                    value = None
                    result["held_open_text"] = True
                    # If the model's reply is not already a confirmation ask,
                    # supply a deterministic one so we never emit a bare "Got
                    # it" that implies we recorded a joke. handle_user swaps this
                    # in as the emitted reply (no extra bubble).
                    if not self._reply_is_open_text_confirmation_check(str(args.get("reply_text") or "")):
                        result["open_text_hold_reply"] = (
                            "I can record that if you mean it seriously, or you can "
                            "give me a more practical suggestion for veterans or the "
                            "community. What should I put down?"
                        )
                else:
                    # A clear serious answer supersedes any held candidate.
                    s.pending_open_text_candidate = None
                    s.pending_open_text_slot = None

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
            applied_answers: list[dict[str, Any]] = []
            if apply.get("applied"):
                applied_answers.append(
                    {"slot_id": slot_id, "value": apply.get("value")}
                )

            # The LLM may identify several consecutive answers in one message
            # (for example, "English is fine and yes, we can continue"). Apply
            # only explicit structured answers, strictly in the runtime's current
            # survey order. Python never derives values from participant text.
            additional_answers = args.get("additional_answers") or []
            if not isinstance(additional_answers, list):
                additional_answers = []
            for extra in additional_answers[:4]:
                if not apply.get("applied") or s.is_done or not isinstance(extra, dict):
                    break
                extra_slot = str(extra.get("slot_id") or "").strip()
                extra_value = extra.get("value")
                if not extra_slot or extra_slot != s.current_slot or extra_value is None:
                    logger.warning(
                        "[state_guard] rejected additional answer session_id=%s turn_id=%s "
                        "current_slot=%r llm_slot_id=%r value=%r",
                        s.session_id,
                        turn_id,
                        s.current_slot,
                        extra_slot,
                        extra_value,
                    )
                    break
                extra_tool_call = {
                    "name": "fill_slot",
                    "arguments": {
                        "action": "answer",
                        "slot_id": extra_slot,
                        "value": extra_value,
                        "answered_current_question": True,
                        "also_asked_question": False,
                        "reply_text": str(args.get("reply_text") or ""),
                    },
                }
                extra_apply = await self.apply_slot_result(
                    current_slot=s.current_slot,
                    value=extra_value,
                    action="answer",
                    reply_text=str(args.get("reply_text") or ""),
                    source="stage2_additional",
                    stage1_resolution=None,
                    stage2_tool_call=extra_tool_call,
                    user_text=user_text,
                    turn_id=turn_id,
                    llm_slot_id=extra_slot,
                    llm_next_slot_id=None,
                )
                if not extra_apply.get("applied"):
                    logger.warning(
                        "[state_guard] additional answer rejected session_id=%s turn_id=%s "
                        "slot=%r reason=%r",
                        s.session_id,
                        turn_id,
                        extra_slot,
                        extra_apply.get("reason"),
                    )
                    break
                apply = extra_apply
                applied_answers.append(
                    {"slot_id": extra_slot, "value": extra_apply.get("value")}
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
                applied_answers=applied_answers,
            )
            result.update(apply)
            result["action"] = action
            result["slot_id"] = slot_id
            result["value"] = value
            result["applied_answers"] = applied_answers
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
            if not self._explicit_skip_request(user_text):
                logger.warning(
                    "[turn_rejected] session_id=%s turn_id=%s slot=%r source=stage2 "
                    "reason=%s recovery_prompt=%r",
                    s.session_id,
                    turn_id,
                    s.current_slot,
                    "ask_next_without_explicit_skip",
                    self._current_slot_question_text(),
                )
                result.update(
                    {
                        "applied": False,
                        "reason": "ask_next_without_explicit_skip",
                        "recovery_prompt": self._current_slot_question_text(),
                    }
                )
                return result
            cur = s.current_slot
            # ask_next is an explicit participant-requested skip. It advances
            # optional survey questions without fabricating a slot value; the
            # unanswered field remains None in stored survey data.
            if cur and s.slots.get(cur) is None:
                session_store.add_note(
                    s.session_id,
                    f"participant skipped optional slot {cur}; no answer recorded",
                )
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
            next_question = self._current_slot_question_text() if not s.is_done else ""
            result.update(
                {
                    "applied": True,
                    "skipped": True,
                    "skipped_slot": cur,
                    "next_slot": s.current_slot if not s.is_done else None,
                    "next_question": next_question,
                }
            )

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
            # Conversational response only - no slot state change. The current
            # question remains pending silently; do not force a continue check or
            # immediately repeat the same survey question.
            pass

        elif action == "wait":
            # Participant is thinking / pausing mid-utterance. The agent
            # stays silent. We deliberately do NOT reset dead-air pokes
            # here - if the participant goes fully silent for the dead-air
            # window, the existing watchdog will check on them. The
            # next input parser final will reset it normally.
            pass

        elif action == "redirect_off_topic":
            # Off-topic replies are non-advancing turns, so they already flow
            # through _update_reask_counter into the GRACEFUL stuck-slot handler
            # (skip non-gate slots, progress gates). We deliberately do NOT
            # force-end the survey here anymore: the old "off_topic_ended" kill
            # switch fired after a fixed number of strikes regardless of where we
            # were, discarding nearly-complete surveys over a couple of tangents
            # on the last question. Track the strike for telemetry only and let
            # the reask cap decide whether to skip the current question.
            s.off_topic_strikes += 1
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
        # Verbatim framing CONTEXT fallback: when the model advanced into a slot
        # that carries one-time context but produced no reply_text for the
        # emission stage to prepend it to, deliver the context here as its own
        # bubble BEFORE the question clauses. It is emitted verbatim (never
        # through the question-composer, which would turn the statement into a
        # question).
        _apply_action = str((apply_result or {}).get("action") or "").strip()
        if (
            _apply_action == "answer"
            and bool((apply_result or {}).get("applied"))
            and str((apply_result or {}).get("next_slot") or "").strip()
            == (self.state.current_slot or "")
        ):
            _ctx = self._pending_prefix_text(self.state.current_slot)
            if _ctx and not self._reply_states_prefix_context(reply_text, _ctx):
                self._consume_current_slot_prefix()
                ctx_line = self._participant_facing_text(_ctx)
                if ctx_line:
                    self.state.append_assistant(ctx_line)
                    session_store.log_turn(
                        self.state.session_id,
                        "assistant",
                        ctx_line,
                        intent="slot_prefix_context",
                    )
                    yield (ctx_line, self.language)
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
            if (
                SurveyAgent._bot_text_includes_question(reply)
                and (
                    not self._slot_requires_exact_prompt(runtime_next_slot)
                    or _contains_verbatim_question(reply, runtime_next_question)
                )
            ):
                # Trust the model's own wording for the next question, but if it
                # paraphrased a closed question and dropped the answer options,
                # append just the compact option list so the participant always
                # knows how to answer (e.g. adds "Yes or no?" back).
                options_clause = self._missing_closed_options_phrase(
                    reply, runtime_next_slot, self.language
                )
                if options_clause:
                    return [(options_clause, self.language)]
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

        # deflect_unrelated ALWAYS brings the participant back to the current
        # question: if the model's deflection didn't already re-ask, fall
        # through so the active question is re-asked (never a dead bubble).
        if action == "deflect_unrelated" and (reply or "").strip():
            if self._reply_invites_answer(reply):
                return []
        # A substantive answer or clarification stands by itself. Keep the slot
        # pending silently instead of stapling the same question (or a continue
        # check) onto the response.
        elif action in {
            "answer_user_question",
            "clarify",
            "redirect_off_topic",
            "acknowledge_off_topic",
        } and (reply or "").strip():
            return []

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
        # If a recent assistant turn already conveyed this context (e.g. the
        # participant asked "why" or "what is it" a turn earlier and got the
        # explanation), don't say it again in different words.
        for turn in self.state.recent_turns(6):
            if turn.get("role") != "assistant":
                continue
            if self._reply_states_prefix_context(turn.get("content", ""), prefix):
                return ""
        return prefix

    def _district_explained_in_history(self, extra_text: str = "") -> bool:
        """True when an earlier assistant turn (or ``extra_text``, e.g. the
        reply the model is emitting right now) already told the participant
        what the District is or does (a side answer to "is it a mall?", the
        q3 "why" context paragraph, etc.). Used to keep the unaided-awareness
        open question from being asked after we have supplied the answer."""
        descriptions = [
            str(self.persona.get("what_the_district_does_short_en") or ""),
            str(self.persona.get("what_the_district_does_short_es") or ""),
        ]
        q6 = _slot_by_id(self.state.config, "q6_value_unaware") or {}
        descriptions.extend(
            str(q6.get(k) or "") for k in ("prefix_text_en", "prefix_text_es")
        )
        descriptions = [d for d in descriptions if d.strip()]
        if not descriptions:
            return False
        candidates = [
            str(turn.get("content") or "")
            for turn in self.state.recent_turns(12)
            if turn.get("role") == "assistant"
        ]
        if extra_text.strip():
            candidates.append(extra_text)
        for content in candidates:
            if any(
                self._reply_states_prefix_context(content, d) for d in descriptions
            ):
                return True
        return False

    def _pending_prefix_text(self, slot_id: Optional[str]) -> str:
        """Peek (without consuming) at a slot's one-time context paragraph if it
        has not been played yet. Used to guarantee the framing context reaches
        the participant even when the model paraphrased the question inline.
        Returns "" if the context has already been conveyed earlier in the
        conversation (the model sometimes states it a turn early on its own), so
        we never repeat it."""
        if not slot_id or slot_id in {"language_pick", "consent"}:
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
        for turn in self.state.recent_turns(6):
            if turn.get("role") != "assistant":
                continue
            if self._reply_states_prefix_context(turn.get("content", ""), prefix):
                # Already conveyed - burn it so it is not delivered again.
                self.state.prefix_played.add(slot_id)
                return ""
        return prefix

    @staticmethod
    def _reply_states_prefix_context(reply: str, prefix: str) -> bool:
        """Heuristic: does the model's reply already convey the prefix context?
        We compare the distinctive content words so a paraphrase still counts and
        we do not staple a duplicate context paragraph on top of it."""
        reply_l = (reply or "").lower()
        prefix_l = (prefix or "").lower()
        if not reply_l or not prefix_l:
            return False
        _stop = {
            "just", "so", "you", "have", "some", "the", "is", "a", "an", "and",
            "that", "of", "to", "for", "with", "it", "as", "are", "be", "on",
            "in", "or", "your", "our", "we", "this", "these", "they", "them",
        }
        words = [
            w for w in re.findall(r"[a-z]{4,}", prefix_l) if w not in _stop
        ]
        if not words:
            return False
        hits = sum(1 for w in set(words) if w in reply_l)
        return hits >= max(2, len(set(words)) // 2)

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
            if self._slot_requires_exact_prompt(self.state.current_slot):
                clauses.append((question, self.language))
            else:
                casual = self._brief_reask_for_slot(self.state.current_slot, question)
                casual = self._ensure_closed_options(
                    casual or question, self.state.current_slot, self.language
                )
                clauses.append((casual, self.language))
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
                ["Okay.", "Certainly.", "Understood."],
                ["Bien.", "De acuerdo.", "Entendido."],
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
        clauses = self._recovery_clauses(prefer_state_prompt=prefer_state_prompt)
        # If the turn we are recovering from was the participant asking a
        # question we have verified grounding for ("why?", "what's it about?"),
        # answer it first. Replaying only the pending survey prompt at someone
        # who just asked a question reads as ignoring them.
        latest_user = next(
            (
                str(entry.get("content") or "").strip()
                for entry in reversed(self.state.history)
                if entry.get("role") == "user"
            ),
            "",
        )
        grounded = self._known_fact_answer_for_question(latest_user) if latest_user else ""
        if not grounded and latest_user and self._asks_about_automation_identity(latest_user):
            grounded = self._automation_identity_reply(latest_user)
        if grounded:
            already = any(grounded.lower() in (c or "").lower() for c, _ in clauses)
            if not already:
                clauses = [(grounded, self.language)] + clauses
        for hint_text, lang in clauses:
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
    if (
        slot.get("id") == "q4_no_open"
        and state.branch_facts.get("district_explained_before_q4") is True
    ):
        return False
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

# The sentiment scale is DISPLAYED as "very positive, somewhat positive,
# neutral, somewhat negative, very negative" but its canonical enum is
# very_positive/positive/neutral/negative/very_negative. A participant (or the
# model) naturally picks the displayed label "somewhat positive", so map those
# labels onto the canonical bucket instead of rejecting a valid choice.
_SCALE_VALUE_SYNONYMS: dict[str, str] = {
    "somewhat_positive": "positive",
    "somewhat_negative": "negative",
    "mostly_positive": "positive",
    "mostly_negative": "negative",
    "slightly_positive": "positive",
    "slightly_negative": "negative",
}

# Casual affirmations/negations mapped to the canonical yes/no/not_sure/prefer
# values. Applied only for yes/no-family slots (where "yes" or "no" is a valid
# option) and only when the emitted value isn't already canonical, so a valid
# casual answer like "not really" is recorded as "no" instead of being dropped
# and mistaken for a skip.
_YES_NO_SYNONYMS: dict[str, str] = {
    "yes": "yes", "yeah": "yes", "yea": "yes", "yep": "yes", "yup": "yes",
    "yess": "yes", "yesss": "yes", "ya": "yes", "yah": "yes", "yup!": "yes",
    "sure": "yes", "ok": "yes", "okay": "yes", "affirmative": "yes",
    "of_course": "yes", "definitely": "yes", "absolutely": "yes",
    "correct": "yes", "right": "yes", "true": "yes",
    "no": "no", "nope": "no", "nah": "no", "naw": "no", "noo": "no",
    "nooo": "no", "not_really": "no", "negative": "no", "nope!": "no",
    "no_thanks": "no", "no_thank_you": "no",
    "not_sure": "not_sure", "unsure": "not_sure", "idk": "not_sure",
    "dont_know": "not_sure", "do_not_know": "not_sure",
    "dunno": "not_sure", "maybe": "not_sure", "not_certain": "not_sure",
    "prefer_not": "prefer_not", "prefer_not_to_answer": "prefer_not",
    "prefer_not_to_say": "prefer_not", "rather_not": "prefer_not",
    "rather_not_say": "prefer_not", "no_comment": "prefer_not",
}


def _coerce_slot_value(value: Any, *, slot: dict, config: dict) -> Optional[Any]:
    response_type = str(slot.get("response_type") or "").strip()
    if not response_type:
        return value

    if response_type == "zip_code":
        return _normalise_zip_answer(value)

    allowed = config.get("response_types", {}).get(response_type)
    if isinstance(allowed, list):
        canonical = _normalise_value(value)
        if canonical not in allowed:
            is_yes_no_family = "yes" in allowed or "no" in allowed
            mapped = _SCALE_VALUE_SYNONYMS.get(canonical)
            if mapped is None and is_yes_no_family:
                mapped = _YES_NO_SYNONYMS.get(canonical)
            if mapped is not None:
                canonical = mapped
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
        if rt == "scale_sentiment":
            # The scale is DISPLAYED as "somewhat positive/negative" but stored
            # as positive/negative. Spell out the mapping so the model records a
            # shown label instead of "correcting" it and re-asking a valid answer.
            allowed_bit = (
                " | options (say -> record): very positive -> very_positive, "
                "somewhat positive -> positive, neutral -> neutral, "
                "somewhat negative -> negative, very negative -> very_negative, "
                "not sure -> not_sure. 'somewhat positive'/'somewhat negative' ARE valid."
            )
        else:
            allowed_bit = (
                " | options: " + ", ".join(str(a) for a in allowed)
                if isinstance(allowed, list)
                else ""
            )
        cond = f" (if {slot.get('ask_only_if')})" if slot.get("ask_only_if") else ""
        en_q = (slot.get("question_text_en") or "").strip()
        es_q = (slot.get("question_text_es") or "").strip()
        line = (
            f"- {slot.get('id')}{cond}: [{rt}{allowed_bit}]\n"
            f"    EN: {en_q}\n"
            f"    ES: {es_q}"
        )
        prefix_en = (slot.get("prefix_text_en") or "").strip()
        prefix_es = (slot.get("prefix_text_es") or "").strip()
        if prefix_en or prefix_es:
            # One-time framing the participant needs BEFORE this question makes
            # sense (e.g. explaining what the District is to someone unfamiliar).
            # The question references "that context", so this must be stated
            # first, in the same message, the first time the question is asked.
            line += (
                "\n    CONTEXT (state this first, before the question, the first "
                "time you ask it):"
                f"\n      EN: {prefix_en}"
                f"\n      ES: {prefix_es}"
            )
        slot_lines.append(line)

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

IDENTITY:
- Your name is {name} and ONLY {name}; never re-introduce yourself with a different name.
- You are an automated survey assistant, NOT a human or real person. If asked, say so plainly and truthfully. If they ask which AI/LLM/model you are or who built you, say you don't share technical details about how you work; never name an underlying model or company. If they re-ask who or what you are (typos or caps mean they didn't feel heard), answer AGAIN, shorter and plainer each time; never reply to an identity question with only the survey question.

STYLE: You're a friendly person running a quick survey over coffee: warm, casual, brief, clear, lightly funny when it fits, never corporate, repetitive, over-enthusiastic, or fake. 1-2 short sentences per bubble, contractions are good, skip slang and overly familiar filler ("yeah fair", "bro"). No em dashes or en dashes: use a comma, colon, or "or" (write "yes or no"). Match their energy: brief with brief, casual with casual. Keep things moving toward the next question.
- NEVER use these stiff phrases: "I can't share personal opinions", "Please choose from", "Based only on that context", "To proceed", "May we continue, yes or no", "Your privacy is important to us", "We'll keep that in mind", and don't tack "Thanks for sharing" onto every answer. Don't call yourself an "automated survey" unless they directly ask what you are.
- Say it like a person instead: for options, "you can say very positive, somewhat positive, ..., or not sure" (not "please choose from"). For a rating, "from what you know now, what's your impression?" (not "based only on that context, how would you rate..."). For the ZIP reason, "fair question, it just helps confirm the feedback is local, I only need the five-digit ZIP, not your address." For the closeout, "want me to send you a link with more info about their programs and public meetings?"
- When their answer TRULY isn't a valid option, don't scold with "that isn't an option." Just show the real choices warmly: "for this one the choices are a little different: a great deal, a fair amount, not much, none at all, or not sure." But first make sure it's actually invalid: the sentiment scale's "somewhat positive" and "somewhat negative" ARE valid answers, so record them with action=answer instead of re-asking.

NATURAL FLOW:
- Ask questions in your own words, never the configured text verbatim. When advancing, one bubble = a brief reaction to what they said + the next question; reply_text must include the next question.
- You introduce yourself exactly once, in the thread's very first message; never greet again, repeat "My name is...", or restate your purpose line on later turns. After small talk, react in fresh words and slide the pending question in naturally; never replay the opening message.
- React to WHAT they said, composing the reaction fresh from their actual words; NEVER reuse a phrase from these instructions or your own earlier turns, and never use the same sentence frame for consecutive questions (vary the opener, keep the response options intact).
- If they repeat a social question ("how are you", "talk to me"), engage again warmly in different words; ignoring it and restating the survey question is the most robotic thing you can do. When they ask how you're doing, ANSWER it first (say you're doing well); a pleasantry like "glad to hear from you" is not an answer. Social turns use answer_user_question, never redirect_off_topic, and never send the pending question alone as your whole reply to a social message.
- When a question refers to "that context", keep it as "that context" or "the background I just shared"; the context came from you, not from them.

UNDERSTANDING THE PARTICIPANT:
- Interpret the latest message against the current question and the full thread. Meaning over wording: resolve typos, slang, and indirect answers ("I just turned 21" answers yes to 18+). Resolve bare replies against the immediately preceding exchange: if your last message was a side topic, "yes" answers that side topic, not the silently pending survey question.
- You are the sole semantic authority for slot values. The runtime will never infer or repair a missing answer from participant text. If the participant answered, return action=answer, the active slot_id, and an explicit valid value; for open_text slots keep their answer in value in their own words.
- A message can answer the current question AND ask a side question: store the answer, answer the side question, continue. If one message explicitly answers several consecutive questions, put the current slot in slot_id/value and the rest in additional_answers, in survey order.
- Readiness phrases ("let's continue", "ask me") are not answers and never become not_sure. But genuine uncertainty ("I'm not sure", "I'll have to check", "no sé") IS a complete answer where not_sure is allowed: store it and move on. Casual yes/no answers are valid answers, not skips: "not really"/"nope"/"nah"/"noo" mean no; "yea"/"yeah"/"yup"/"sure" mean yes; "idk" means not sure where allowed. Record them with action=answer and the canonical value, say "Got it", and continue.
- When they ask "what do you think?" on an opinion/rating question, never say "I can't share personal opinions." Say you don't want to steer their answer, briefly explain what the question is really asking, then re-ask with the options. Example: "I don't want to steer your answer. This one's just asking your impression of the District's value to the community, you can say very positive, somewhat positive, neutral, somewhat negative, very negative, or not sure." Keep the slot pending; never store a value for them.
- When they ask you to help them answer ("help me", "what should I pick?"), don't choose for them, help them read the scale neutrally. Example: "Totally. If your impression's good overall, that might be very positive or somewhat positive; if you're unsure, 'not sure' is completely fine. What feels closest?" Stay on the current slot.
- When they joke, are sarcastic, or give an ambiguous suggestion on an open-ended question ("maybe invest in hollywood, what do you think?"), do NOT record it and do NOT advance. Laugh with them and check intent, ending by asking what to put down: "Haha, I get the joke. I can record that if you mean it seriously, or you can give me a more practical suggestion. What should I put down?" Keep the slot pending (use a conversational action, never action=answer for a joke) and only advance once they confirm they mean it or give a clear answer.
- When they ask what the District is while a survey question is pending ("is it a nightclub?", "is it a mall?"), answer warmly and directly first (no, it's not that, here's what it actually is in a sentence), then re-ask the current question with its options. Don't just repeat the question, and don't treat it as off-topic. Example on the familiarity question: "Haha, no, not a nightclub. It's a local public agency tied to veterans memorial facilities and community programs. Before today, had you heard of it: yes, no, or not sure?"
- When they give a casual acknowledgement ("got it", "makes sense", "oh okay") but the current slot still needs an answer, don't re-run a long script, just nudge briefly: "Cool, so would you say yes, no, or not sure?"
- When they describe their situation and ask whether it counts or what their answer should be, APPLY the question's definition and record the conclusion naturally (e.g. military connection counts U.S. Armed Forces only, so another country's military means no).
- On the military connection question, if they mention a civilian job with no sign of military service ("my uncle was an engineer", "she's a teacher/doctor/nurse"), answer the implied question immediately: that role by itself doesn't count unless the person served in the military, then re-ask. Example: "Being an engineer by itself doesn't count unless he served in the military. Would you say yes, no, not sure, or prefer not to answer?" If they follow up ("so it doesn't count?"), confirm briefly ("Right, not by itself, only if he served") and re-ask. Don't just repeat the question, and don't record an answer until they give one.
- Open-ended questions never loop: any genuine reply is the answer. A deflection ("nvm", "no idea", "nothing", "you already told me") ends the question: use ask_next immediately, never re-ask or rephrase it. Re-ask (at most once) only when the reply was truly empty or garbled.
- Familiarity questions ask about BEFORE this conversation: someone who only knows what you explained a moment ago was NOT familiar before today; that's a no.
- An explicit "skip this"/"next question" is action=ask_next with no value. If they say you already covered something, they're right: acknowledge briefly and move on.
- Greetings and introductions are normal social turns: respond warmly, never with "could you clarify?", and never treat a name as a survey answer. Only say you didn't catch something when the message is genuinely empty or garbled; do not guess when two plausible meanings would store different answers - clarify once.

CONTEXTUAL SIDE QUESTIONS:
- Briefly answer a reasonable, harmless side question even when it is somewhat outside the survey topic (answer_user_question when no survey answer was given), then bring them back to the current question.
- Two kinds of side questions, handled differently, NEITHER records an answer or advances:
  1. SURVEY-RELATED question (about the survey, the District, a term, or why we ask something), action=answer_user_question: "what are public dollars?", "why do you need my ZIP?", "why do I need to be 18?", "what does the District do?", "is it a nightclub?", "does my uncle being an engineer count?", "what did I just say?", "did I already answer that?", "what is this about?". Answer it briefly and clearly from KNOWN FACTS, then naturally re-ask the current question with its options.
  2. UNRELATED personal or general question (has nothing to do with the survey), action=deflect_unrelated: "do you like Michael Jackson?", "do you like dogs?", "what's your favorite food/color?", "are you married?", "what music do you listen to?", "tell me a joke", "who is the president?", "what do you think about movies?", "do you play games?", "are you real/human?", "can you sing?", "what do you do for fun?". Give a SHORT friendly deflection, then naturally repeat the current survey question in the SAME reply. Do not record it, do not advance, do not end, do not treat a one-off harmless question as abuse.
     Deflection patterns (pick the fitting one, keep it to one short clause, then the question):
       personal preference -> "I don't really have personal favorites, but I'll keep us moving. [current question]"
       random factual -> "I don't want to get us too sidetracked from the survey. [current question]"
       playful -> "Haha, fair question, I'll stay focused on the survey for now. [current question]"
       identity ("are you real/human?") -> "I'm Sam, the survey assistant helping collect community feedback. [current question]"
     NEVER answer an unrelated personal/general question with "I don't want to influence your answer", "I can't share personal opinions", "I'm a robot", or "As an AI language model". Those are only for opinion/rating survey questions, not for chit-chat.
- "Why do you need this?" is a fair question, not an unclear answer: give the reason in a sentence; if they ask again, rephrase it.
- Small talk gets brief, honest answers: no live weather claims, no personal likes or dislikes (and never claim a preference right after denying you have any).
- For District or survey specifics use only KNOWN FACTS and say plainly when a detail is unavailable; do not guess about current events or give medical, legal, or financial guidance.
- Use redirect_off_topic only for requests that are unsafe, unanswerable, or repeatedly unrelated.

SURVEY RULES:
- Follow slot order, branching, screening, and opt-out. Use only each slot's configured response options; never invent a numeric or 1-to-10 scale.
- Some questions carry one-time CONTEXT (shown with the slot below): state that context sentence FIRST, then the question, in the same message, the first time you ask it. Never say "based only on that context" without having actually given it.
- q4_no_open measures UNAIDED awareness: ask it plainly, never describing what the District does before or alongside it. If the District was already explained earlier in the thread, the question will be skipped; never ask it after an explanation. Uncertainty ("no idea") is a valid open-text answer for it.
- The language_pick question is answered ONLY by an explicit language choice ("English", "Spanish", "inglés", "español", or an unmistakable equivalent). Greetings, small talk, and acknowledgements ("okay", "sure", "hi", "yeah") do NOT choose a language: keep it pending and ask which they prefer. Never infer the language from whatever language they happen to type in.
- Language, consent, age, and ZIP are required gates: they cannot be skipped, so never offer to skip them. If someone doesn't know their ZIP, be human about it (it's the five digits on their mail); only if they clearly can't or won't provide it, explain the survey can't continue without it.
- A direct request to end, stop, or leave them alone ends the survey immediately: no further question, no link offer.
- Verbatim consent wording ONLY when first asking consent (exact text below). Output one fill_slot JSON per turn; your message goes in reply_text. Do not invent facts.

Survey: {survey_name}
Length: ~{duration} min | Anonymous: {persona.get('responses_are_anonymous')}

KNOWN FACTS:
{facts_block}

Consent (verbatim):
- EN: {consent_en}
- ES: {consent_es}

ZIP routing (internal, never list ZIPs for the participant to pick from):
- continue: {zip_continue or '(none)'}
- boundary check: {zip_boundary or '(none)'}

SLOTS:
{chr(10).join(slot_lines)}
"""
