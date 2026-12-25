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
