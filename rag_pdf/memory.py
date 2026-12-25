import re

FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|its|they|them|this|that|these|those|there|also|above|previous|same|why|how|what about|and then|explain more|elaborate)\b",
    re.IGNORECASE,
)


def build_contextual_query(question: str, messages: list[dict], max_turns: int = 4) -> str:
    question = question.strip()
    if not question or not messages:
        return question
    previous = [m.get("content", "").strip() for m in messages
                if m.get("role") == "user" and m.get("content", "").strip()]
    if not previous or (len(question.split()) > 7 and not FOLLOW_UP_PATTERN.search(question)):
        return question
    context = " ".join(previous[-max_turns:])
    return f"{context}\nFollow-up question: {question}"


def recent_history(messages: list[dict], max_turns: int = 4) -> list[dict]:
    return [dict(item) for item in messages[-max_turns * 2:]]
