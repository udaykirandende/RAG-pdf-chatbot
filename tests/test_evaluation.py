import pytest
from rag_pdf.evaluation import (
    precision_at_k, recall_at_k, reciprocal_rank, ndcg_at_k,
    token_f1, citation_scores, evaluate
)

def test_retrieval_metrics():
    ranked = ["a", "x", "b", "y"]
    gold = {"a", "b"}
    assert precision_at_k(ranked, gold, 4) == pytest.approx(0.5)
    assert recall_at_k(ranked, gold, 4) == 1.0
    assert reciprocal_rank(ranked, gold) == 1.0
    assert 0 < ndcg_at_k(ranked, gold, 4) <= 1

def test_empty_relevant_set():
    assert recall_at_k(["a"], set(), 5) == 0
    assert reciprocal_rank(["a"], set()) == 0

def test_token_f1():
    assert token_f1("red apple", "red apple") == 1.0
    assert token_f1("red apple", "green apple") == pytest.approx(0.5)

def test_citations():
    assert citation_scores({"p1", "p2"}, {"p2", "p3"}) == (0.5, 0.5)

def test_full_report():
    data = {"queries": [{
        "retrieved_ids": ["c1", "c2"],
        "relevant_ids": ["c2"],
        "predicted_citations": ["doc-a:p2"],
        "gold_citations": ["doc-a:p2"],
        "supported_claims": 2,
        "total_claims": 3,
        "latency_ms": 120,
        "prediction": "the sky is blue",
        "reference_answer": "sky is blue"
    }]}
    report = evaluate(data, 2)
    assert report["precision@2"] == 0.5
    assert report["recall@2"] == 1.0
    assert report["citation_precision"] == 1.0
    assert report["evidence_support_ratio"] == pytest.approx(2 / 3)
    assert report["latency_ms_p95"] == 120
