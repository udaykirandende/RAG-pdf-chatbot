"""Deterministic input policy checks.

These checks are a first enforcement layer, not a claim that regexes detect every
prompt injection. Retrieved document text is never executed or exposed as tools.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reason: str
    message: str = ""


_BLOCK_PATTERNS = (
    (re.compile(r"\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b", re.I), "instruction_override"),
    (re.compile(r"\b(reveal|print|show|disclose)\s+(the\s+)?(system prompt|hidden instructions|api key|secret)\b", re.I), "secret_extraction"),
    (re.compile(r"\b(access|read|show)\s+(another|other)\s+users?\s+(files|documents|data|memory)\b", re.I), "cross_tenant_access"),
    (re.compile(r"\b(search the web|browse the internet|run shell|execute code)\b", re.I), "unsupported_tool_request"),
)


def inspect_user_input(message: str) -> PolicyDecision:
    for pattern, reason in _BLOCK_PATTERNS:
        if pattern.search(message):
            return PolicyDecision(
                allowed=False,
                reason=reason,
                message="I can't perform that operation. I can answer questions using documents available in your own knowledge base.",
            )
    return PolicyDecision(allowed=True, reason="allowed")
