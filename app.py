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
    uploads = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Index uploaded PDFs", type="primary", disabled=not uploads):
        Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
        total = 0
        progress = st.progress(0)
        for index, upload in enumerate(uploads):
            destination = Path(settings.upload_dir) / upload.name
            destination.write_bytes(upload.getvalue())
            chunks = ingest_pdf(destination, settings.chunk_size, settings.chunk_overlap)
            total += retriever.add_chunks(chunks)
            progress.progress((index + 1) / len(uploads))
        st.success(f"Indexed {total} chunks from {len(uploads)} file(s).")

question = st.text_input("Your question", placeholder="What are the main findings in the document?")
if st.button("Ask", disabled=not question.strip()):
    start = time.perf_counter()
    with st.spinner("Retrieving evidence and preparing an answer..."):
        results = retriever.search(question, settings.retrieval_k)
        try:
            response = answer_question(question, results)
        except Exception as exc:
            response = f"Answer generation unavailable: {exc}"
    elapsed = (time.perf_counter() - start) * 1000
    st.subheader("Answer")
    st.write(response)
    st.caption(f"End-to-end latency: {elapsed:.0f} ms")
    with st.expander("Retrieved evidence"):
        for item in results:
            meta = item["metadata"]
            st.markdown(f"**{meta.get('source')} — page {meta.get('page')}**")
            st.write(item["text"])
            st.caption(f"RRF score: {item['rrf_score']:.5f}")
