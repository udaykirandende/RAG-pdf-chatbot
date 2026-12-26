from rag_pdf.memory import build_contextual_query, recent_history
from rag_pdf.response_cache import ResponseCache


def test_short_follow_up_uses_previous_user_question():
    history = [{"role": "user", "content": "Explain a full-wave rectifier"}]
    query = build_contextual_query("What is its working principle?", history)
    assert "full-wave rectifier" in query
    assert "working principle" in query


def test_standalone_question_is_not_prefixed():
    history = [{"role": "user", "content": "Explain a full-wave rectifier"}]
    question = "Define propagation delay in digital circuits"
    assert build_contextual_query(question, history) == question


def test_cache_exact_hit_and_scope_isolation(tmp_path):
    cache = ResponseCache(str(tmp_path / "cache.sqlite3"), semantic_threshold=0.99)
    vector = [1.0, 0.0]
    cache.put("What is RAG?", "scope-a", vector, "RAG answer")
    assert cache.get("what is rag?", "scope-a", vector) == ("RAG answer", "exact")
    assert cache.get("what is rag?", "scope-b", vector) == (None, None)


def test_cache_semantic_hit_requires_same_scope(tmp_path):
    cache = ResponseCache(str(tmp_path / "cache.sqlite3"), semantic_threshold=0.95)
    cache.put("What is RAG?", "scope-a", [1.0, 0.0], "RAG answer")
    assert cache.get("Explain RAG", "scope-a", [0.999, 0.01]) == ("RAG answer", "semantic")
    assert cache.get("Explain RAG", "scope-b", [0.999, 0.01]) == (None, None)


def test_recent_history_is_bounded():
    messages = [{"role": role, "content": str(i)} for i, role in enumerate(
        ["user", "assistant", "user", "assistant", "user", "assistant"]
    )]
    assert len(recent_history(messages, max_turns=2)) == 4
