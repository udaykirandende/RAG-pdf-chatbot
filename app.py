import time
from pathlib import Path
import streamlit as st

from rag_pdf.config import settings
from rag_pdf.ingestion import ingest_document
from rag_pdf.retrieval import HybridRetriever
from rag_pdf.generation import answer_question
from rag_pdf.visual import requires_visual_evidence, load_visual_evidence
from rag_pdf.memory import build_contextual_query, recent_history
from rag_pdf.response_cache import ResponseCache

SUPPORTED_TYPES = ["pdf", "docx", "doc", "txt", "md", "png", "jpg", "jpeg", "tif", "tiff"]

st.set_page_config(page_title="AI ASSISTANT", page_icon="🤖", layout="wide")
st.title("AI ASSISTANT")
st.caption("Your AI assistant for questions about uploaded documents.")


@st.cache_resource
def get_retriever():
    return HybridRetriever()


@st.cache_resource
def get_response_cache():
    return ResponseCache(settings.response_cache_db, settings.response_cache_ttl,
                         settings.semantic_cache_threshold)


retriever = get_retriever()
response_cache = get_response_cache()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Knowledge base")
    st.caption(f"Cosine similarity threshold: {settings.similarity_threshold:.2f}")
    st.caption(f"OCR mode: {settings.ocr_mode}")
    st.caption("Visual analysis runs only when a query needs visual evidence.")
    st.caption(f"Conversational memory: last {settings.chat_history_turns} turns (this session)")
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()

    uploads = st.file_uploader("Upload documents", type=SUPPORTED_TYPES, accept_multiple_files=True)
    if st.button("Index uploaded documents", type="primary", disabled=not uploads):
        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        progress = st.progress(0)
        indexed, failed = [], []
        for index, upload in enumerate(uploads):
            filename = Path(upload.name).name
            destination = upload_dir / filename
            staged = upload_dir / f".staging_{filename}"
            try:
                staged.write_bytes(upload.getvalue())
                chunks = ingest_document(
                    staged, settings.chunk_size, settings.chunk_overlap,
                    settings.ocr_mode, settings.ocr_min_chars, settings.trocr_model,
                    source_name=filename
                )
                if not chunks:
                    raise ValueError("No readable text was extracted from this file.")
                staged.replace(destination)
                retriever.delete_document(filename)
                count = retriever.add_chunks(chunks)
                indexed.append(f"{filename}: {count} chunks")
            except Exception as exc:
                failed.append(f"{filename}: {exc}")
            finally:
                if staged.exists():
                    staged.unlink()
            progress.progress((index + 1) / len(uploads))
        if indexed:
            st.success("Indexed / replaced: " + "; ".join(indexed))
        for message in failed:
            st.error(message)

    st.divider()
    st.subheader("Indexed documents")
    documents = retriever.list_documents()
    if not documents:
        st.caption("No documents indexed yet.")
    for document in documents:
        left, right = st.columns([4, 1])
        left.write(f"**{document['source']}**")
        left.caption(f"{document['chunks']} chunks")
        if right.button("Delete", key=f"delete_{document['source']}"):
            deleted = retriever.delete_document(document["source"])
            stored_file = Path(settings.upload_dir) / document["source"]
            if stored_file.exists():
                stored_file.unlink()
            st.success(f"Deleted {document['source']} ({deleted} chunks).")
            st.rerun()

    st.divider()
    confirm_reset = st.checkbox("I understand this clears the entire index")
    if st.button("Reset knowledge base", disabled=not confirm_reset):
        deleted = retriever.reset()
        upload_dir = Path(settings.upload_dir)
        if upload_dir.exists():
            for file_path in upload_dir.iterdir():
                if file_path.is_file() and not file_path.name.startswith("."):
                    file_path.unlink()
        st.success(f"Knowledge base reset. Removed {deleted} indexed chunks.")
        st.rerun()

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("I am an AI assistant. How can I help you?")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question or follow up on the previous answer...")
if question and question.strip():
    history = recent_history(st.session_state.messages, settings.chat_history_turns)
    retrieval_query = build_contextual_query(question, history)
    started = time.perf_counter()
    visual_query = requires_visual_evidence(retrieval_query)
    with st.spinner("Retrieving evidence and preparing an answer..."):
        results = retriever.search(retrieval_query, settings.retrieval_k)
        visual_images = (
            load_visual_evidence(results, settings.upload_dir, settings.visual_max_pages)
            if visual_query and results else []
        )
        evidence_ids = [item["id"] for item in results]
        evidence_ids.extend("visual:" + str(item["source"]) + ":" + str(item["page"]) for item in visual_images)
        model_name = settings.groq_vision_model if visual_images else settings.groq_model
        scope = response_cache.scope_key(evidence_ids, history, model_name)
        query_vector = retriever.encoder.encode(
            [retrieval_query], normalize_embeddings=True
        )[0].tolist()
        response, cache_kind = response_cache.get(retrieval_query, scope, query_vector)

        if response is None:
            if results or visual_images:
                try:
                    response = answer_question(question, results, visual_images, history)
                except Exception as exc:
                    response = f"Answer generation unavailable: {exc}"
            else:
                response = (
                    "No evidence met the configured similarity threshold. "
                    "Try rephrasing the question or reviewing the indexed documents."
                )
            if not response.startswith("Answer generation unavailable:"):
                response_cache.put(retrieval_query, scope, query_vector, response)

    elapsed = (time.perf_counter() - started) * 1000
    caption = (f"End-to-end latency: {elapsed:.0f} ms | Cache: {cache_kind or 'miss'} | "
               f"Visual route: {'yes' if visual_query else 'no'}")
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({
        "role": "assistant", "content": response + f"\n\n_{caption}_"
    })
    st.rerun()
