import os
import sys
import types

os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-that-is-long-enough-for-unit-tests")

# API unit tests mock the vector stack because these cases must not initialize it.
for module_name in ("chromadb", "sentence_transformers", "rank_bm25"):
    try:
        __import__(module_name)
    except ImportError:
        sys.modules[module_name] = types.ModuleType(module_name)
if "rank_bm25" in sys.modules and not hasattr(sys.modules["rank_bm25"], "BM25Okapi"):
    sys.modules["rank_bm25"].BM25Okapi = object
if "sentence_transformers" in sys.modules and not hasattr(sys.modules["sentence_transformers"], "SentenceTransformer"):
    sys.modules["sentence_transformers"].SentenceTransformer = object

import pytest
from fastapi import HTTPException

import api
from rag_pdf.persistent_store import PersistentStore


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    store = PersistentStore(str(tmp_path / "users.sqlite3"))
    monkeypatch.setattr(api, "store", store)
    return store


def test_register_returns_token_and_token_resolves_user(isolated_store):
    result = api.register(api.RegisterRequest(email="person@example.com", password="a-long-test-password"))
    user_id = api.current_user(result.access_token)
    assert user_id
    assert result.token_type == "bearer"


def test_conversation_access_is_scoped_to_authenticated_user(isolated_store):
    user_id, error = isolated_store.register("owner@example.com", "a-long-test-password")
    other_id, other_error = isolated_store.register("other@example.com", "another-long-password")
    assert error is None and other_error is None

    created = api.create_conversation(api.ConversationCreate(title="My notes"), user_id)
    assert created["title"] == "My notes"
    conversation_id = created["conversation_id"]

    assert api.get_messages(conversation_id, user_id)["messages"] == []
    with pytest.raises(HTTPException) as exc:
        api.get_messages(conversation_id, other_id)
    assert exc.value.status_code == 404


def test_expired_or_invalid_token_is_rejected():
    with pytest.raises(HTTPException) as exc:
        api.current_user("not-a-valid-jwt")
    assert exc.value.status_code == 401



def test_chat_greeting_and_name_introduction_do_not_call_document_retrieval(isolated_store, monkeypatch):
    user_id, error = isolated_store.register("chat@example.com", "a-long-test-password")
    assert error is None
    monkeypatch.setattr(api, "_retriever", lambda user: (_ for _ in ()).throw(AssertionError("retrieval should not run")))

    greeting = api.chat(api.ChatRequest(question="Hello"), user_id)
    assert "Hello!" in greeting["answer"]

    intro = api.chat(api.ChatRequest(question="My name is Uday Kiran."), user_id)
    assert "Uday Kiran" in intro["answer"]
    assert isolated_store.get_memories(user_id)["name"] == "Uday Kiran"


def test_chat_recalls_last_question_without_pdf_retrieval(isolated_store, monkeypatch):
    user_id, error = isolated_store.register("recall@example.com", "a-long-test-password")
    assert error is None
    conversation_id = isolated_store.create_conversation(user_id)
    isolated_store.add_message(user_id, conversation_id, "user", "Explain hybrid retrieval.")
    isolated_store.add_message(user_id, conversation_id, "assistant", "It combines dense and lexical search.")
    monkeypatch.setattr(api, "_retriever", lambda user: (_ for _ in ()).throw(AssertionError("retrieval should not run")))

    result = api.chat(
        api.ChatRequest(question="What was my last question?", conversation_id=conversation_id),
        user_id,
    )
    assert "Explain hybrid retrieval." in result["answer"]
    assert result["memory_used"] is True


def test_chat_who_am_i_recalls_saved_name_without_document_retrieval(isolated_store, monkeypatch):
    user_id, error = isolated_store.register("identity@example.com", "a-long-test-password")
    assert error is None
    conversation_id = isolated_store.create_conversation(user_id)
    monkeypatch.setattr(api, "_retriever", lambda user: (_ for _ in ()).throw(AssertionError("retrieval should not run")))

    api.chat(api.ChatRequest(question="My name is Uday! ", conversation_id=conversation_id), user_id)
    result = api.chat(api.ChatRequest(question="Who am I?", conversation_id=conversation_id), user_id)
    assert "Uday" in result["answer"]
    assert result["memory_used"] is True


def test_acknowledgement_uses_deterministic_path_without_retrieval(isolated_store, monkeypatch):
    user_id, error = isolated_store.register("ack@example.com", "a-long-test-password")
    assert error is None
    monkeypatch.setattr(api, "_retriever", lambda user: (_ for _ in ()).throw(AssertionError("retrieval should not run")))
    result = api.chat(api.ChatRequest(question="Thank you!"), user_id)
    assert result["route"] == "deterministic_conversation"
    assert result["llm_called"] is False
    assert result["cache"] == "deterministic"


def test_unmatched_factual_query_abstains_without_general_knowledge_llm(isolated_store, monkeypatch):
    user_id, error = isolated_store.register("grounded@example.com", "a-long-test-password")
    assert error is None

    class EmptyRetriever:
        def search(self, query, k):
            return []

    monkeypatch.setattr(api, "_retriever", lambda user: EmptyRetriever())
    result = api.chat(api.ChatRequest(question="Explain quantum mechanics"), user_id)
    assert result["route"] == "document_abstention"
    assert result["llm_called"] is False
    assert "insufficient supporting evidence" in result["answer"]
