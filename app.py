import time
from pathlib import Path
import streamlit as st

from rag_pdf.config import settings
from rag_pdf.ingestion import ingest_document
from rag_pdf.retrieval import HybridRetriever
from rag_pdf.generation import answer_question
from rag_pdf.visual import requires_visual_evidence, load_visual_evidence

SUPPORTED_TYPES = ["pdf", "docx", "doc", "txt", "md", "png", "jpg", "jpeg", "tif", "tiff"]

st.set_page_config(page_title="Document RAG Chatbot", page_icon="📚", layout="wide")
st.title("Document RAG Chatbot")
st.caption("Ask questions grounded in your PDFs, Word documents, text files, and images.")


@st.cache_resource
def get_retriever():
    return HybridRetriever()


retriever = get_retriever()

with st.sidebar:
    st.subheader("Knowledge base")
    st.caption(f"Cosine similarity threshold: {settings.similarity_threshold:.2f}")
    st.caption(f"OCR mode: {settings.ocr_mode}")
    st.caption("Visual analysis runs only when a query needs visual evidence.")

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

question = st.text_input("Your question", placeholder="Ask about your indexed documents...")
if st.button("Ask", disabled=not question.strip()):
    start = time.perf_counter()
    visual_query = requires_visual_evidence(question)
    with st.spinner("Retrieving evidence and preparing an answer..."):
        results = retriever.search(question, settings.retrieval_k)
        visual_images = (
            load_visual_evidence(results, settings.upload_dir, settings.visual_max_pages)
            if visual_query and results else []
        )
        if results or visual_images:
            try:
                response = answer_question(question, results, visual_images)
            except Exception as exc:
                response = f"Answer generation unavailable: {exc}"
        else:
            response = (
                "No evidence met the configured similarity threshold. "
                "Try rephrasing the question or reviewing the indexed documents."
            )
    elapsed = (time.perf_counter() - start) * 1000
    st.subheader("Answer")
    st.write(response)
    st.caption(f"End-to-end latency: {elapsed:.0f} ms | Visual route: {'yes' if visual_query else 'no'}")
    with st.expander("Retrieved evidence"):
        if not results:
            st.caption("No text chunks passed the similarity filter.")
        for item in results:
            meta = item["metadata"]
            st.markdown(f"**{meta.get('source')} — page {meta.get('page')}**")
            if meta.get("section"):
                st.caption(f"Section: {meta['section']}")
            st.write(item["text"])
            st.caption(f"Cosine similarity: {item['similarity']:.3f} | RRF score: {item['rrf_score']:.5f}")
        if visual_images:
            st.caption(f"Vision model received {len(visual_images)} relevant page image(s).")
