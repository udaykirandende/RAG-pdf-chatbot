from .config import settings

SYSTEM_PROMPT = """You answer questions using only the supplied PDF excerpts.
If the excerpts do not contain the answer, say that the documents do not provide
enough information. Do not use outside knowledge. Do not invent source labels
or page numbers. A deterministic source list will be appended by the application."""


def answer_question(question: str, evidence: list[dict]) -> str:
    if not evidence:
        return "I could not find sufficiently similar evidence in the indexed PDFs."
    if not settings.groq_api_key:
        raise RuntimeError("Set GROQ_API_KEY in .env to enable answer generation.")
    from groq import Groq

    excerpts = []
    for i, item in enumerate(evidence, start=1):
        meta = item["metadata"]
        label = f"[{meta.get('source', 'PDF')}, p. {meta.get('page', '?')}]"
        excerpts.append(f"EXCERPT {i} {label}\n{item['text']}")
    prompt = f"Question: {question}\n\nEvidence:\n" + "\n\n".join(excerpts)
    response = Groq(api_key=settings.groq_api_key).chat.completions.create(
        model=settings.groq_model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
    )
    answer = response.choices[0].message.content or ""
    source_labels = []
    for item in evidence:
        meta = item["metadata"]
        label = f"{meta.get('source', 'PDF')}, p. {meta.get('page', '?')}"
        if label not in source_labels:
            source_labels.append(label)
    sources = "\n".join(f"- {label}" for label in source_labels)
    return f"{answer.strip()}\n\n**Sources**\n{sources}".strip()
