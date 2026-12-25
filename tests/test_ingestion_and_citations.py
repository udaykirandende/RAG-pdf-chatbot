import pytest
from rag_pdf.evaluation import citation_scores
from rag_pdf.ingestion import split_pages


def test_chunking_preserves_page_and_source():
    chunks = split_pages(
        [{"page": 3, "text": "alpha beta gamma delta"}],
        "notes.pdf",
        chunk_size=12,
        overlap=3,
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
        {"handbook.pdf, p.\u202f2"},
        {"handbook.pdf, p. 2"},
    ) == (1.0, 1.0)
