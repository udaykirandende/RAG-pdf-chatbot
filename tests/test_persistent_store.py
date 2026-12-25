from rag_pdf.persistent_store import PersistentStore


def test_user_registration_and_authentication(tmp_path):
    store = PersistentStore(str(tmp_path / "users.sqlite3"))
    user_id, error = store.register("person@example.com", "correct horse battery")
    assert error is None
    assert user_id
    assert store.authenticate("PERSON@example.com", "correct horse battery") == user_id
    assert store.authenticate("person@example.com", "wrong password") is None


def test_duplicate_email_and_short_password_are_rejected(tmp_path):
    store = PersistentStore(str(tmp_path / "users.sqlite3"))
    assert store.register("person@example.com", "short")[0] is None
    user_id, error = store.register("person@example.com", "correct horse battery")
    assert error is None
    duplicate_id, duplicate_error = store.register("PERSON@example.com", "another safe password")
    assert duplicate_id is None
    assert "already exists" in duplicate_error


def test_conversation_persists_and_isolated_by_user(tmp_path):
    store = PersistentStore(str(tmp_path / "users.sqlite3"))
    user_a, _ = store.register("a@example.com", "password for user a")
    user_b, _ = store.register("b@example.com", "password for user b")
    conversation_id = store.create_conversation(user_a)
    store.add_message(user_a, conversation_id, "user", "Explain transformers")
    store.add_message(user_a, conversation_id, "assistant", "Transformers use attention.")

    # A fresh store instance simulates the application restarting the next day.
    reopened = PersistentStore(str(tmp_path / "users.sqlite3"))
    assert reopened.latest_or_create_conversation(user_a) == conversation_id
    assert reopened.load_messages(user_a, conversation_id) == [
        {"role": "user", "content": "Explain transformers"},
        {"role": "assistant", "content": "Transformers use attention."},
    ]
    try:
        reopened.load_messages(user_b, conversation_id)
        assert False, "A different account must not read this conversation."
    except PermissionError:
        pass


def test_clear_conversation_does_not_delete_account(tmp_path):
    store = PersistentStore(str(tmp_path / "users.sqlite3"))
    user_id, _ = store.register("person@example.com", "correct horse battery")
    conversation_id = store.create_conversation(user_id)
    store.add_message(user_id, conversation_id, "user", "Hello")
    store.clear_conversation(user_id, conversation_id)
    assert store.load_messages(user_id, conversation_id) == []
    assert store.authenticate("person@example.com", "correct horse battery") == user_id
