import time
from pathlib import Path
import streamlit as st
from rag_pdf.config import settings
from rag_pdf.ingestion import ingest_pdf
from rag_pdf.retrieval import HybridRetriever
from rag_pdf.generation import answer_question

st.set_page_config(page_title="RAG PDF Chatbot", page_icon="📄", layout="wide")
st.title("RAG PDF Chatbot")
st.caption("Ask questions grounded in your uploaded PDF documents.")

@st.cache_resource
def get_retriever():
    return HybridRetriever()

retriever = get_retriever()

with st.sidebar:
    st.subheader("Knowledge base")
    st.caption(f"Cosine similarity threshold: {settings.similarity_threshold:.2f}")
    st.caption(f"PDF extraction mode: {settings.ocr_mode}")

    uploads = st.file_uploader(
        "Upload PDF files", type=["pdf"], accept_multiple_files=True
    )
    if st.button("Index uploaded PDFs", type="primary", disabled=not uploads):
        Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
        progress = st.progress(0)
        indexed, failed = [], []
        for index, upload in enumerate(uploads):
            # Strip any client-supplied directory components.
            filename = Path(upload.name).name
            destination = Path(settings.upload_dir) / filename
            try:
                destination.write_bytes(upload.getvalue())
                chunks = ingest_pdf(
                    destination,
                    settings.chunk_size,
                    settings.chunk_overlap,
                    ocr_mode=settings.ocr_mode,
                    min_native_chars=settings.ocr_min_chars,
                    handwriting_model=settings.trocr_model,
                )
                if not chunks:
                    raise ValueError(
                        "No readable text was extracted. Try OCR mode 'tesseract' "
                        "or 'trocr' for scanned/handwritten pages."
                    )
                # Replace an existing document only after extraction succeeds.
                retriever.delete_document(filename)
                count = retriever.add_chunks(chunks)
                indexed.append(f"{filename}: {count} chunks")
            except Exception as exc:
                failed.append(f"{filename}: {exc}")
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
            for file_path in upload_dir.glob("*.pdf"):
                file_path.unlink()
        st.success(f"Knowledge base reset. Removed {deleted} indexed chunks.")
        st.rerun()

question = st.text_input(
    "Your question", placeholder="What are the main findings in the document?"
)
if st.button("Ask", disabled=not question.strip()):
    start = time.perf_counter()
    with st.spinner("Retrieving evidence and preparing an answer..."):
        results = retriever.search(question, settings.retrieval_k)
        if results:
            try:
                response = answer_question(question, results)
            except Exception as exc:
                response = f"Answer generation unavailable: {exc}"
        else:
            response = (
                "No evidence met the configured similarity threshold. "
                "Try rephrasing the question or reviewing the indexed PDFs."
            )
    elapsed = (time.perf_counter() - start) * 1000
    st.subheader("Answer")
    st.write(response)
    st.caption(f"End-to-end latency: {elapsed:.0f} ms")
    with st.expander("Retrieved evidence"):
        if not results:
            st.caption("No evidence passed the similarity filter.")
        for item in results:
            meta = item["metadata"]
            st.markdown(f"**{meta.get('source')} — page {meta.get('page')}**")
            st.write(item["text"])
            st.caption(
                f"Cosine similarity: {item['similarity']:.3f} | "
                f"RRF score: {item['rrf_score']:.5f}"
            )
