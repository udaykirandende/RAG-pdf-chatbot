import pytest

from rag_pdf.evaluation import citation_scores
from rag_pdf.ingestion import split_pages
from rag_pdf.visual import requires_visual_evidence


def test_chunking_preserves_page_and_source():
    chunks = split_pages(
        [{"page": 3, "text": "alpha beta gamma delta"}],
        "notes.pdf", chunk_size=12, overlap=3,
    )
    assert chunks
    assert all(chunk.source == "notes.pdf" for chunk in chunks)
    assert all(chunk.page == 3 for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_chunking_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        split_pages([{"page": 1, "text": "text"}], "x.pdf", 10, 10)


def test_empty_citation_sets_are_not_perfect():
    assert citation_scores(set(), set()) == (0.0, 0.0)


def test_citation_whitespace_is_normalized():
    assert citation_scores(
        {"handbook.pdf, p.\u202f2"}, {"handbook.pdf, p. 2"}
    ) == (1.0, 1.0)


@pytest.mark.parametrize("query", [
    "Explain the circuit diagram",
    "What is the output of this circuit?",
    "Interpret the Bode plot",
    "What does the graph show?",
])
def test_visual_queries_are_routed_to_vision(query):
    assert requires_visual_evidence(query)


@pytest.mark.parametrize("query", [
    "Define propagation delay",
    "What is a multiplexer?",
    "Explain the Routh stability criterion",
])
def test_normal_concept_questions_remain_text_only(query):
    assert not requires_visual_evidence(query)


def test_docx_section_chunking_preserves_heading():
    chunks = split_pages(
        [{"page": 1, "section": "Introduction", "text": "A short section."}],
        "notes.docx", chunk_size=100, overlap=10,
    )
    assert chunks[0].section == "Introduction"

from docx import Document
from rag_pdf.ingestion import ingest_document


def test_txt_ingestion_keeps_original_source_name(tmp_path):
    source = tmp_path / ".staging_notes.txt"
    source.write_text("Retrieval augmented generation uses retrieved evidence.", encoding="utf-8")
    chunks = ingest_document(source, source_name="notes.txt")
    assert chunks
    assert all(chunk.source == "notes.txt" for chunk in chunks)


def test_docx_ingestion_extracts_heading_and_body(tmp_path):
    path = tmp_path / "lecture.docx"
    document = Document()
    document.add_heading("Root Locus", level=1)
    document.add_paragraph("Root locus describes closed-loop pole movement.")
    document.save(path)
    chunks = ingest_document(path)
    assert chunks
    assert chunks[0].section == "Root Locus"
    assert "closed-loop pole movement" in chunks[0].text
