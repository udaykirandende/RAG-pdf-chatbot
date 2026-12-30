from rag_pdf.intent import classify_conversation_intent, conversation_response


def test_greeting_is_deterministic():
    assert classify_conversation_intent("Hello!!!") == "greeting"
    assert "Hello" in conversation_response("greeting")


def test_acknowledgement_is_deterministic():
    assert classify_conversation_intent("Thank you!") == "acknowledgement"


def test_technical_followup_is_not_misclassified_as_social():
    assert classify_conversation_intent("Thanks, now explain hybrid retrieval") == "knowledge"
    assert classify_conversation_intent("What about its advantages?") == "knowledge"


def test_social_phrase_inside_a_question_does_not_bypass_retrieval():
    assert classify_conversation_intent("Hi, explain vector databases") == "knowledge"
