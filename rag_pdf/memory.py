"""Conversation and long-term profile memory helpers.

Memory intent is handled before document retrieval so questions about the user's
previous messages are never rejected by a PDF similarity threshold.
"""
import hashlib
import re

FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|its|they|them|this|that|these|those|there|also|above|previous|same|"
    r"why|how|what about|and then|explain more|elaborate)\b", re.IGNORECASE
)
MEMORY_PATTERNS = [
    re.compile(r"\b(last|previous|earlier)\s+(question|thing|message)\b", re.I),
    re.compile(r"\bwhat\s+did\s+i\s+(ask|say|tell you)\b", re.I),
    re.compile(r"\bwhat\s+was\s+my\s+(last|previous)\b", re.I),
    re.compile(r"\bwhat\s+is\s+my\s+name\b", re.I),
    re.compile(r"\bwho\s+am\s+i\b", re.I),
    re.compile(r"\b(tell me|describe)\s+(who\s+i\s+am|about myself)\b", re.I),
    re.compile(r"\bwhat\s+do\s+you\s+(know|remember)\s+about\s+me\b", re.I),
    re.compile(r"\bwhat\s+have\s+i\s+told\s+you\b", re.I),
    re.compile(r"\bsearch\s+(my\s+)?(memory|chat history|conversation history)\b", re.I),
]
GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|good morning|good afternoon|good evening|howdy)[!. ,]*$",
    re.I,
)
NAME_PATTERNS = [
    re.compile(r"\bmy name is\s+([A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,3})", re.I),
    re.compile(r"\bcall me\s+([A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,3})", re.I),
    re.compile(r"\b(?:i am|i'm)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b"),
]
NAME_STOPWORDS = {"a", "an", "the", "student", "engineer", "developer", "learning", "working", "from", "currently"}


def is_memory_question(question: str) -> bool:
    return any(pattern.search(question) for pattern in MEMORY_PATTERNS)


def is_greeting(question: str) -> bool:
    return bool(GREETING_PATTERN.match(question.strip()))


def extract_profile_facts(message: str) -> dict[str, str]:
    facts = {}
    for pattern in NAME_PATTERNS:
        match = pattern.search(message)
        if match:
            candidate = " ".join(match.group(1).strip(" .,!?:;").split())
            for separator in (" and ", " i'm ", " i am ", " from ", " currently "):
                candidate = candidate.split(separator, 1)[0].strip()
            if candidate and candidate.split()[0].lower() not in NAME_STOPWORDS:
                facts["name"] = candidate
                break
    role_match = re.search(
        r"\bI am (?:a|an) (student|fresher|graduate|developer|engineer|analyst|"
        r"software engineer|AI engineer|data analyst|data scientist)\b", message, re.I
    )
    if role_match:
        facts["role"] = role_match.group(1).lower()

    location_match = re.search(
        r"\b(?:I am from|I live in|I am based in|from)\s+"
        r"([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,2})\b", message
    )
    if location_match:
        facts["location"] = location_match.group(1).strip()

    education_match = re.search(
        r"\bI (?:completed|graduated with|am pursuing|am studying)\s+"
        r"([^,.!?;]{2,80})", message, re.I
    )
    if education_match:
        facts["education"] = education_match.group(1).strip()

    explicit_memory = re.match(r"^\s*(?:please\s+)?remember(?:\s+that)?\s+(.+)$", message, re.I)
    if explicit_memory:
        remembered = explicit_memory.group(1).strip().strip(" .,!?:;")
        if remembered:
            key = "note_" + hashlib.sha1(remembered.casefold().encode("utf-8")).hexdigest()[:12]
            facts[key] = remembered[:500]

    return facts


def build_contextual_query(question: str, messages: list[dict], max_turns: int = 4) -> str:
    question = question.strip()
    if not question or not messages or is_memory_question(question):
        return question
    if not FOLLOW_UP_PATTERN.search(question):
        return question
    previous = [m.get("content", "").strip() for m in messages
                if m.get("role") == "user" and m.get("content", "").strip()]
    if not previous:
        return question
    context = " ".join(previous[-max_turns:])
    return f"{context}\nFollow-up question: {question}"


def recent_history(messages: list[dict], max_turns: int = 8) -> list[dict]:
    return [dict(item) for item in messages[-max_turns * 2:]]


def format_memory_answer(question: str, memories: dict[str, str],
                         last_question: str | None, recalled_messages: list[dict]) -> str:
    q = question.casefold()
    if any(term in q for term in ("last question", "previous question", "last thing", "last message", "previous message", "what did i ask", "what did i say")):
        if last_question:
            return f"Your last question in this conversation was: **{last_question}**"
        return "You haven't asked another question in this conversation yet."

    if "name" in q and not re.search(r"\bwho\s+am\s+i\b", q):
        name = memories.get("name")
        if not name:
            for item in recalled_messages:
                if item.get("role") == "user":
                    name = extract_profile_facts(item.get("content", "")).get("name")
                    if name:
                        break
        return f"Your name is **{name}**." if name else "You haven't told me your name in this conversation history yet."

    if re.search(r"\bwho\s+am\s+i\b|\b(tell me|describe)\s+(who\s+i\s+am|about myself)\b", q):
        profile = dict(memories)
        for item in recalled_messages:
            if item.get("role") == "user":
                for key, value in extract_profile_facts(item.get("content", "")).items():
                    profile.setdefault(key, value)
        if profile:
            name = profile.get("name")
            details = []
            for key in ("role", "location", "education"):
                if profile.get(key):
                    details.append(f"{key.replace('_', ' ').title()}: {profile[key]}")
            notes = [value for key, value in profile.items() if key.startswith("note_")]
            identity = f"You are **{name}**" if name else "Here is what I know about you"
            if details:
                identity += ". " + "; ".join(details)
            if notes:
                identity += ". Remembered preferences/details: " + "; ".join(notes)
            return identity + "."
        return "I don't have enough saved profile information to identify you yet. Tell me your name or a few details, and I can save them."

    if memories or recalled_messages:
        lines = []
        if memories:
            lines.extend(
                f"- **{'Remembered detail' if key.startswith('note_') else key.replace('_', ' ').title()}:** {value}"
                for key, value in memories.items()
            )
        if recalled_messages:
            lines.append("\nRelevant things from your earlier messages:")
            lines.extend(f"- {item['content'][:350]}" for item in recalled_messages[:5])
        return "Here is what I can recall from your saved account memory:\n" + "\n".join(lines)
    return "I don't have any saved personal details or matching earlier messages yet. Tell me what you'd like me to remember."

DOCUMENT_SPECIFIC_PATTERN = re.compile(
    r"\b(according to (the )?(uploaded )?(pdf|document|file|notes)|from (the )?(uploaded )?(pdf|document|file|notes)|"
    r"in (the )?(uploaded )?(pdf|document|file|notes)|based on (the )?(uploaded )?(pdf|document|file)|"
    r"what does (the )?(uploaded )?(pdf|document|file) say|what is (this|that|the) (pdf|document|file) about)\b", re.I
)


def is_document_specific(question: str) -> bool:
    if DOCUMENT_SPECIFIC_PATTERN.search(question):
        return True
    mentions_document = re.search(r"\b(pdf|document|file|notes)\b", question, re.I)
    asks_about_document = re.search(
        r"\b(from|in|according|based|say|extract|summari[sz]e|explain|find|locate)\b",
        question, re.I
    )
    return bool(mentions_document and asks_about_document)
