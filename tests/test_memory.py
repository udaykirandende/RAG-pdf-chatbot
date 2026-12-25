from rag_pdf.memory import (
    extract_profile_facts, format_memory_answer, is_greeting,
    is_memory_question, is_document_specific,
)
from rag_pdf.persistent_store import PersistentStore


def test_name_introduction_is_extracted_and_saved(tmp_path):
    facts = extract_profile_facts("Hi, my name is Uday Kiran and I am a student from Hyderabad.")
    assert facts == {"name": "Uday Kiran", "role": "student", "location": "Hyderabad"}
    store = PersistentStore(str(tmp_path / "memory.sqlite3"))
    user_id, error = store.register("person@example.com", "a-long-test-password")
    assert error is None
    store.save_memory(user_id, "name", facts["name"])
    reopened = PersistentStore(str(tmp_path / "memory.sqlite3"))
    assert reopened.get_memories(user_id)["name"] == "Uday Kiran"


def test_memory_intent_bypasses_document_retrieval():
    assert is_memory_question("What was my last question?")
    assert is_memory_question("What is my name?")
    assert is_memory_question("Who am I?")
    assert is_greeting("Hello")
    assert not is_greeting("Hello, can you explain RAG?")
    assert is_document_specific("According to the uploaded PDF, what is the answer?")
    assert is_document_specific("Explain this topic from CS IMP short.pdf.")


def test_last_question_is_recalled_from_persistent_conversation(tmp_path):
    store = PersistentStore(str(tmp_path / "memory.sqlite3"))
    user_id, _ = store.register("person@example.com", "a-long-test-password")
    conversation_id = store.create_conversation(user_id)
    store.add_message(user_id, conversation_id, "user", "My name is Uday Kiran.")
    store.add_message(user_id, conversation_id, "assistant", "Nice to meet you.")
    store.add_message(user_id, conversation_id, "user", "Explain vector databases.")
    store.add_message(user_id, conversation_id, "assistant", "They store embeddings.")
    previous = store.last_user_question(user_id, conversation_id)
    assert previous == "Explain vector databases."
    answer = format_memory_answer("What was my last question?", {}, previous, [])
    assert "Explain vector databases." in answer


def test_memory_answer_uses_saved_profile():
    answer = format_memory_answer("What is my name?", {"name": "Uday Kiran"}, None, [])
    assert "Uday Kiran" in answer



def test_explicit_remember_instruction_is_persistable():
    facts = extract_profile_facts("Remember that I prefer concise answers.")
    assert len(facts) == 1
    key, value = next(iter(facts.items()))
    assert key.startswith("note_")
    assert value == "I prefer concise answers"


def test_who_am_i_returns_saved_profile_instead_of_document_fallback():
    answer = format_memory_answer(
        "Who am I?",
        {"name": "Uday", "role": "student", "location": "Hyderabad"},
        None,
        [],
    )
    assert "Uday" in answer
    assert "Student: student" in answer
    assert "Location: Hyderabad" in answer
