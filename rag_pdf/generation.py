import base64
from io import BytesIO
from .config import settings

SYSTEM_PROMPT = """Answer using only the supplied document evidence. If the evidence is insufficient,
say so. Do not use outside knowledge or invent source labels or page numbers. For visual
questions, inspect supplied page images and combine them with retrieved text. State uncertainty
when handwriting, symbols, or diagram connections are unclear."""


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


def answer_question(question: str, evidence: list[dict],
                    visual_images: list[dict] | None = None,
                    conversation_history: list[dict] | None = None) -> str:
    if not evidence and not visual_images:
        return "I could not find sufficiently similar evidence in the indexed documents."
    if not settings.groq_api_key:
        raise RuntimeError("Set GROQ_API_KEY in .env to enable answer generation.")
    from groq import Groq

    excerpts = []
    for i, item in enumerate(evidence, start=1):
        meta = item["metadata"]
        label = f"[{meta.get('source', 'document')}, p. {meta.get('page', '?')}]"
        if meta.get("section"):
            label += f" [{meta['section']}]"
        excerpts.append(f"EXCERPT {i} {label}\n{item['text']}")
    history_text = ""
    if conversation_history:
        history_text = "\n".join(
            str(item.get("role", "user")).title() + ": " + str(item.get("content", ""))
            for item in conversation_history
        )
    user_content = [{"type": "text", "text": (
        (f"Recent conversation (for resolving references only):\n{history_text}\n\n" if history_text else "") +
        f"Question: {question}\n\nRetrieved text evidence:\n" +
        ("\n\n".join(excerpts) if excerpts else "No text chunks were retrieved.")
    )}]
    model = settings.groq_model
    if visual_images:
        model = settings.groq_vision_model
        for item in visual_images:
            buffer = BytesIO()
            item["image"].save(buffer, format="JPEG", quality=85)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            user_content.append({"type": "text", "text": f"Visual evidence: {item['source']}, page {item['page']}."})
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}
            })

    response = Groq(api_key=settings.groq_api_key).chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content}
        ],
    )
    answer = response.choices[0].message.content or ""
    sources = _source_list(evidence)
    if visual_images:
        visual_sources = [f"- {item['source']}, p. {item['page']} (page image)" for item in visual_images]
        sources = "\n".join(filter(None, [sources, *visual_sources]))
    return f"{answer.strip()}\n\n**Sources**\n{sources}".strip()
