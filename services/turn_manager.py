"""Deterministic answer-support checks shared by the survey agent."""

from __future__ import annotations

import re
from typing import Any, Optional


def candidate_is_supported_by_user_text(
    candidate_value: Any,
    user_text: str,
    response_type: Optional[str],
    current_slot: Optional[str],
) -> bool:
    candidate = str(candidate_value or "").strip().lower()
    text = str(user_text or "").strip().lower()
    rt = (response_type or "").strip().lower()
    slot = (current_slot or "").strip().lower()
    if not candidate or not text:
        return False

    text_words = set(re.findall(r"\b[\w']+\b", text))

    if slot == "language_pick" or rt == "language_choice":
        en_tokens = {"english", "en"}
        es_tokens = {"spanish", "es", "espanol", "español"}
        if candidate == "en":
            return bool(text_words & en_tokens)
        if candidate == "es":
            return bool(text_words & es_tokens)
        return False

    if rt in {"yes_no", "yes_no_unsure", "yes_no_prefer_not"}:
        # Yes/no values can terminate or screen out a session, so a token
        # appearing somewhere in the utterance is not enough evidence. Require
        # the answer to lead the message ("sure, but what is this about?") or
        # use an explicit consent/refusal phrase. This also prevents phrases
        # such as "no worries" and "no idea" from becoming destructive "no"
        # answers.
        head = text.lstrip(" \t\r\n,.;:!?-")
        yes_pattern = re.compile(
            r"^(?:yes|yeah|yep|yup|sure|absolutely|definitely|okay|ok|fine|"
            r"sounds good|of course|go ahead|continue|let'?s do it|i agree|"
            r"i consent|i(?:'m| am) in|sí|si|claro|por supuesto|de acuerdo|"
            r"adelante)\b"
        )
        no_pattern = re.compile(
            r"^(?:no|nope|nah|stop|don'?t continue|do not continue|i decline|"
            r"i(?:'d| would) rather not|rather not|not really|"
            r"i don'?t think so|i do not think so|no gracias)\b"
        )
        non_answer_no_prefixes = (
            "no idea",
            "no clue",
            "no problem",
            "no worries",
            "no doubt",
            "no wait",
            "no hold on",
            "no hang on",
            "no but wait",
        )
        correction_no = re.compile(
            r"^(?:no|nope|nah)\b\s*[,;:.-]?\s*"
            r"(?:the one before|the previous|not this|not that|i mean|i meant)\b"
        )
        unsure_markers = {
            "not sure", "dont know", "don't know", "i dont know", "i don't know",
            "maybe", "unsure",
        }
        if candidate == "yes":
            return bool(yes_pattern.search(head))
        if candidate == "no":
            if (
                any(head.startswith(prefix) for prefix in non_answer_no_prefixes)
                or correction_no.search(head)
            ):
                return False
            return bool(no_pattern.search(head))
        if candidate == "not_sure":
            return any(marker in text for marker in unsure_markers)
        if candidate == "prefer_not":
            return "prefer not" in text or "rather not" in text
        return False

    if rt == "zip_code":
        zip_match = re.search(r"\b\d{5}\b", text)
        return bool(zip_match and zip_match.group(0) == candidate)

    if rt in {"scale_sentiment", "scale_confidence"}:
        if rt == "scale_sentiment":
            numeric_match = re.search(
                r"\b(?:i(?:'d|d)?\s+say|i\s+would\s+say|i(?:'d|d)?\s+give\s+it|"
                r"i\s+would\s+give\s+it|rate(?:\s+it)?|rating(?:\s+is)?)\s+"
                r"(?:like\s+)?(?:a\s+)?(10|[0-9])\b",
                text,
            )
            if not numeric_match and re.fullmatch(r"\s*(10|[0-9])\s*", text):
                numeric_match = re.match(r"\s*(10|[0-9])", text)
            if numeric_match:
                rating = int(numeric_match.group(1))
                expected = (
                    "very_negative" if rating <= 1 else
                    "negative" if rating <= 4 else
                    "neutral" if rating == 5 else
                    "positive" if rating <= 8 else
                    "very_positive"
                )
                return candidate == expected
        normalized = text.replace("-", "_").replace(" ", "_")
        if candidate in normalized:
            return True
        synonyms = {
            "very_positive": {"very positive", "amazing"},
            "positive": {"positive", "postive", "postiive", "possitive"},
            "neutral": {"neutral"},
            "negative": {"negative"},
            "very_negative": {"very negative"},
            "not_sure": {
                "not sure",
                "not certain",
                "dont know",
                "don't know",
                "do not know",
                "no idea",
                "unsure",
                "no sé",
                "no se",
                "no estoy seguro",
                "no estoy segura",
            },
            "a_great_deal": {
                "a great deal", "very much", "very confident",
                "really confident", "extremely confident",
            },
            "a_fair_amount": {
                "a fair amount", "some", "somewhat confident",
                "fairly confident", "pretty confident",
            },
            "not_much": {"not much", "little"},
            "none_at_all": {"none at all", "zero confidence"},
        }
        return any(phrase in text for phrase in synonyms.get(candidate, set()))

    if rt == "open_text":
        return False
    return candidate in text
