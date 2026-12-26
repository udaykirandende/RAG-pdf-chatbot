import base64
from io import BytesIO
from .config import settings

SYSTEM_PROMPT = """Answer using only the supplied document evidence. If the evidence is insufficient,
say so. Do not use outside knowledge or invent source labels or page numbers. For visual
questions, inspect supplied page images and combine them with retrieved text. State uncertainty
when handwriting, symbols, or diagram connections are unclear. Respond in the same language as the user's latest question unless another language is explicitly requested."""

CHAT_SYSTEM_PROMPT = """You are a helpful, clear, conversational AI assistant.
Use the saved user memories and conversation history when relevant. Remember details the user
shares about themselves in this conversation; do not claim to remember facts that are not in
the supplied memory or history. For greetings, respond naturally. When the user introduces
themselves, acknowledge the introduction and use their name if it is available. For ordinary
questions, answer helpfully using your general knowledge. If the user explicitly asks what an
uploaded document says, do not invent document content; explain that document retrieval did
not find supporting evidence. Never claim that every question must be answered from a PDF. Always respond in the same language as the user's latest message unless they explicitly request another language. When uncertain, prefer the language used in the user's wording."""


def _source_list(evidence: list[dict]) -> str:
    labels = []
    for item in evidence:
        meta = item["metadata"]
        label = f"{meta.get('source', 'document')}, p. {meta.get('page', '?')}"
        if meta.get("section"):
            label += f", section: {meta['section']}"
        if label not in labels:
            labels.append(label)
    return "\n".join(f"- {label}" for label in labels)


def answer_chat(question: str, conversation_history: list[dict] | None = None,
                user_memories: dict[str, str] | None = None,
                document_search_attempted: bool = False) -> str:
    """Generate normal conversational answers without requiring PDF evidence."""
    if not settings.groq_api_key:
        raise RuntimeError("Set GROQ_API_KEY in .env to enable answer generation.")
    from groq import Groq

    memories = user_memories or {}
    memory_text = "\n".join(f"- {key}: {value}" for key, value in memories.items()) or "No saved profile facts yet."
    history = (conversation_history or [])[-16:]
    messages = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]
    messages.append({"role": "system", "content": f"Saved user memory:\n{memory_text}"})
    for item in history:
        role = item.get("role")
        content = str(item.get("content", ""))
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[-6000:]})
    prefix = ""
    if document_search_attempted:
        prefix = ("I couldn't find a sufficiently relevant passage in the currently indexed documents. "
                  "The following is a general answer, not a claim about your uploaded PDFs.\n\n")
    messages.append({"role": "user", "content": question})
    response = Groq(api_key=settings.groq_api_key).chat.completions.create(
        model=settings.groq_model, temperature=0.2, messages=messages
    )
    return prefix + (response.choices[0].message.content or "").strip()


def answer_question(question: str, evidence: list[dict],
                    visual_images: list[dict] | None = None,
                    conversation_history: list[dict] | None = None) -> str:
    if not evidence and not visual_images:
        return "I could not find sufficiently similar evidence in the indexed documents."
    if not settings.groq_api_key:
        raise RuntimeError("Set GROQ_API_KEY in .env to enable answer generation.")
    from groq import Groq

    # Vision requests have a strict input-token budget. Keep their text context
    # compact; the page images are the primary evidence for diagram questions.
    is_visual = bool(visual_images)
    excerpts = []
    remaining_chars = 3000 if is_visual else 12000
    for i, item in enumerate(evidence, start=1):
        if remaining_chars <= 0:
            break
        meta = item["metadata"]
        label = f"[{meta.get('source', 'document')}, p. {meta.get('page', '?')}]"
        if meta.get("section"):
            label += f" [{meta['section']}]"
        excerpt = str(item["text"])[:remaining_chars]
        excerpts.append(f"EXCERPT {i} {label}\n{excerpt}")
        remaining_chars -= len(excerpt)
    history_text = ""
    if conversation_history:
        history_items = conversation_history[-2:] if is_visual else conversation_history[-16:]
        history_limit = 500 if is_visual else 6000
        history_text = "\n".join(
            str(item.get("role", "user")).title() + ": " + str(item.get("content", ""))[-history_limit:]
            for item in history_items
        )
    user_content = [{"type": "text", "text": (
        (f"Recent conversation (for resolving references only):\n{history_text}\n\n" if history_text else "") +
        f"Question: {question}\n\nRetrieved text evidence:\n" +
        ("\n\n".join(excerpts) if excerpts else "No text chunks were retrieved.")
    )}]
    model = settings.groq_model
    if visual_images:
        model = settings.groq_vision_model
        # At most two page images, resized before encoding. JPEG quality alone
        # does not sufficiently reduce vision-token usage; pixel dimensions matter.
        for item in visual_images[:2]:
            image = item["image"].convert("RGB").copy()
            image.thumbnail((768, 768))
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=72, optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            user_content.append({"type": "text", "text": f"Visual evidence: {item['source']}, page {item['page']}."})
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})

    client = Groq(api_key=settings.groq_api_key)
    request_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    try:
        response = client.chat.completions.create(
            model=model, temperature=0, messages=request_messages
        )
    except Exception as exc:
        # A stale GROQ_VISION_MODEL in .env should not permanently break visual Q&A.
        # Retry only model-not-found responses with Groq's currently documented
        # multimodal model; preserve all other API errors.
        if visual_images and getattr(exc, "status_code", None) == 404 and model != "qwen/qwen3.8-27b":
            response = client.chat.completions.create(
                model="qwen/qwen3.8-27b", temperature=0, messages=request_messages
            )
        else:
            raise
    answer = response.choices[0].message.content or ""
    sources = _source_list(evidence)
    if visual_images:
        visual_sources = [f"- {item['source']}, p. {item['page']} (page image)" for item in visual_images]
        sources = "\n".join(filter(None, [sources, *visual_sources]))
    return f"{answer.strip()}\n\n**Sources**\n{sources}".strip()
