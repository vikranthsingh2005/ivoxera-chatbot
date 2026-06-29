"""Load and post-process survey_config.json.

The JSON is data-only: slot definitions, allowed values, branch rules,
persona facts, legally-verbatim text, and runtime invariant numbers.
The dialogue itself is generated live by the LLM (see services.survey_agent).

This loader resolves the ``{name}`` placeholder used inside language_pick
prompts (and anywhere else persona name appears) using PERSONA_NAME or the
configured persona name.
"""

from __future__ import annotations

import json
from typing import Any

from config import PERSONA_NAME, SURVEY_CONFIG_PATH

_NAME_PLACEHOLDER = "{name}"



def validate_survey_config(config: dict[str, Any]) -> None:
    """Fail fast on a structurally broken survey_config.json.

    Catches the mistakes that otherwise surface as confusing mid-session
    failures: no slots, slots missing an id/response_type, duplicate ids,
    missing required flow gates, branch/ask_only_if references to unknown
    slots, and slots whose response_type has no entry in response_types.
    Raises RuntimeError listing every problem found."""
    problems: list[str] = []

    slots = config.get("survey_slots")
    if not isinstance(slots, list) or not slots:
        raise RuntimeError("survey_config.json: 'survey_slots' must be a non-empty list")

    response_types = config.get("response_types")
    known_response_types = set(response_types.keys()) if isinstance(response_types, dict) else set()

    seen_ids: set[str] = set()
    for idx, slot in enumerate(slots):
        if not isinstance(slot, dict):
            problems.append(f"survey_slots[{idx}] is not an object")
            continue
        sid = slot.get("id")
        if not isinstance(sid, str) or not sid.strip():
            problems.append(f"survey_slots[{idx}] is missing a non-empty 'id'")
            continue
        if sid in seen_ids:
            problems.append(f"duplicate slot id {sid!r}")
        seen_ids.add(sid)
        rtype = slot.get("response_type")
        if not isinstance(rtype, str) or not rtype.strip():
            problems.append(f"slot {sid!r} is missing a 'response_type'")
        elif known_response_types and rtype not in known_response_types:
            problems.append(
                f"slot {sid!r} uses response_type {rtype!r} not declared in response_types"
            )

    # Pre-survey flow gates live OUTSIDE survey_slots (the agent state machine
    # drives them): the language prompt is a top-level 'language_pick' section
    # and consent text lives in verbatim_text. Make sure they exist.
    if not isinstance(config.get("language_pick"), dict):
        problems.append("missing top-level 'language_pick' section")
    verbatim = config.get("verbatim_text")
    if not isinstance(verbatim, dict) or not any(
        str(k).startswith("consent_question") for k in verbatim
    ):
        problems.append("verbatim_text is missing a consent_question entry")

    # Cross-references: next_slot / branch targets and ask_only_if dependencies
    # must point at slots that actually exist.
    for slot in slots:
        if not isinstance(slot, dict):
            continue
        sid = slot.get("id", "?")
        for key in ("next_slot", "next_slot_id"):
            target = slot.get(key)
            if isinstance(target, str) and target.strip() and target not in seen_ids:
                problems.append(f"slot {sid!r} {key} -> unknown slot {target!r}")
        cond = slot.get("ask_only_if")
        if isinstance(cond, str) and cond.strip():
            ref = cond.strip().split()[0]
            if ref and ref not in seen_ids and ref not in known_response_types:
                # ask_only_if leads with a slot id in the supported micro-DSL.
                problems.append(
                    f"slot {sid!r} ask_only_if references unknown slot {ref!r}"
                )

    if problems:
        raise RuntimeError(
            "survey_config.json failed validation:\n  - " + "\n  - ".join(problems)
        )


def _substitute_placeholder(node: Any, *, replacement: str) -> Any:
    if isinstance(node, dict):
        return {k: _substitute_placeholder(v, replacement=replacement) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute_placeholder(item, replacement=replacement) for item in node]
    if isinstance(node, str) and _NAME_PLACEHOLDER in node:
        return node.replace(_NAME_PLACEHOLDER, replacement)
    return node


def load_survey_config() -> dict[str, Any]:
    """Load survey_config.json and resolve the text-chat persona name."""
    with open(SURVEY_CONFIG_PATH, "r", encoding="utf-8") as handle:
        config_data = json.load(handle)

    persona = config_data.get("persona", {}) or {}
    configured_name = (
        PERSONA_NAME
        or (persona.get("name") or "").strip()
        or (persona.get("name_female") or "").strip()
        or "Sam"
    )

    if not configured_name:
        raise RuntimeError("survey_config.json is missing a persona name")

    validate_survey_config(config_data)

    config_data = _substitute_placeholder(config_data, replacement=configured_name)

    persona = config_data.setdefault("persona", {})
    persona["name"] = configured_name
    return config_data
