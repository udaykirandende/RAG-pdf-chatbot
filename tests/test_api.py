import os

os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-that-is-long-enough-for-unit-tests")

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
