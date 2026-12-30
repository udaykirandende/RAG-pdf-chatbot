"""Low-latency deterministic routing for social conversation.

Only exact, unambiguous social turns bypass retrieval and the LLM. Any message
that does not match a narrow allow-list is treated as a document-grounded query.
"""
from __future__ import annotations

import re
import string
from typing import Literal

Intent = Literal["greeting", "acknowledgement", "closing", "smalltalk", "knowledge"]

_NORMALIZE = str.maketrans("", "", string.punctuation)
_PATTERNS: dict[str, set[str]] = {
    "greeting": {
        "hi", "hello", "hey", "good morning", "good afternoon",
        "good evening", "howdy", "hi there", "hello there",
    },
    "acknowledgement": {
        "thanks", "thank you", "thanks a lot", "thank you so much",
        "got it", "understood", "okay", "ok", "alright", "sounds good",
        "that helps", "thats helpful",
    },
    "closing": {"bye", "goodbye", "see you", "see you later", "good night"},
    "smalltalk": {"how are you", "how are you doing", "whats up"},
}


def _normalize(message: str) -> str:
    value = message.casefold().strip().translate(_NORMALIZE)
    return " ".join(value.split())


def classify_conversation_intent(message: str) -> Intent:
    """Return a deterministic intent; never infer social intent from keywords."""
    normalized = _normalize(message)
    for intent, phrases in _PATTERNS.items():
        if normalized in phrases:
            return intent  # type: ignore[return-value]
    return "knowledge"


def conversation_response(intent: Intent, memories: dict[str, str] | None = None) -> str:
    memories = memories or {}
    name = memories.get("name")
    if intent == "greeting":
        return f"Hello, {name}! How can I help you today?" if name else "Hello! How can I help you today?"
    if intent == "acknowledgement":
        return "You're welcome. Let me know if you need anything else."
    if intent == "closing":
        return "Goodbye. You can return whenever you need help with your documents."
    if intent == "smalltalk":
        return "I'm working normally and ready to help with your documents. What would you like to know?"
    raise ValueError("Knowledge queries must be handled by document retrieval.")
