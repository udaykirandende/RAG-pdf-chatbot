import time
from pathlib import Path
import streamlit as st

from rag_pdf.config import settings
from rag_pdf.ingestion import ingest_document
from rag_pdf.retrieval import HybridRetriever
from rag_pdf.generation import answer_question, answer_chat
from rag_pdf.visual import requires_visual_evidence, load_visual_evidence
from rag_pdf.memory import (build_contextual_query, recent_history, is_memory_question,
                            is_greeting, extract_profile_facts, format_memory_answer,
                            is_document_specific)
from rag_pdf.response_cache import ResponseCache
from rag_pdf.persistent_store import PersistentStore
from rag_pdf.speech import transcribe_audio

SUPPORTED_TYPES = ["pdf", "docx", "doc", "txt", "md", "png", "jpg", "jpeg", "tif", "tiff"]

st.set_page_config(page_title="UdayKiran AI", page_icon="🤖", layout="wide")

# One-time migration: the previous app defaulted to Dark. Move existing
# sessions to System once, while preserving Light/Dark choices made afterward.
if st.session_state.get("theme_setting_version") != 2:
    st.session_state.ui_theme = "System"
    st.session_state.theme_setting_version = 2
elif "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "System"

theme = st.session_state.ui_theme

# System mode follows the browser/operating-system preference. Manual choices
# override it without changing any backend or document-processing behavior.
theme_css = """
:root {
  color-scheme: light;
  --app-bg: #ffffff;
  --panel-bg: #f7f7f8;
  --text-color: #202123;
  --muted-color: #6b7280;
  --border-color: #e5e7eb;
  --user-bubble: #f4f4f4;
}
"""
if theme == "System":
    theme_css += """
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --app-bg: #212121;
    --panel-bg: #2f2f2f;
    --text-color: #ececec;
    --muted-color: #a1a1aa;
    --border-color: #454545;
    --user-bubble: #303030;
  }
}
"""
elif theme == "Dark":
    theme_css = """
:root {
  color-scheme: dark;
  --app-bg: #212121;
  --panel-bg: #2f2f2f;
  --text-color: #ececec;
  --muted-color: #a1a1aa;
  --border-color: #454545;
  --user-bubble: #303030;
}
"""

page_bg = "var(--app-bg)"
panel_bg = "var(--panel-bg)"
text_color = "var(--text-color)"
muted_color = "var(--muted-color)"
border_color = "var(--border-color)"
user_bubble = "var(--user-bubble)"


st.markdown(f"""
<style>
{theme_css}

.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background: {page_bg};
  color: {text_color};
}}

[data-testid="stHeader"] {{
  background: transparent;
}}

[data-testid="stMainBlockContainer"] {{
  max-width: 960px;
  padding-top: 1.75rem;
  padding-bottom: 13rem;
}}

[data-testid="stSidebar"] {{
  background: {panel_bg};
  border-right: 1px solid {border_color};
}}

[data-testid="stSidebar"] * {{
  color: {text_color};
}}

[data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"],
[data-testid="stTabs"],
[data-testid="stForm"],
[data-testid="stAlert"] {{
  color: {text_color};
}}

[data-testid="stAppViewContainer"] [data-testid="stVerticalBlock"] > div {{
  color: {text_color};
}}

[data-testid="stTabs"] [role="tab"] {{
  color: {text_color} !important;
}}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {{
  background-color: {panel_bg} !important;
  color: {text_color} !important;
  -webkit-text-fill-color: {text_color} !important;
  border-color: {border_color} !important;
}}

[data-testid="stForm"] {{
  background: transparent;
}}

[data-testid="stButton"] button,
[data-testid="stFormSubmitButton"] button {{
  border-color: {border_color};
}}

[data-testid="stChatMessage"] {{
  border: 0;
  padding: 1.15rem 1.1rem;
  border-radius: 16px;
  margin-bottom: .55rem;
}}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
  background: {user_bubble};
}}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {{
  line-height: 1.7;
}}

/* All text input fields: login, signup and chat */
[data-testid="stTextInput"] input,
[data-testid="stTextInput"] input:focus,
[data-testid="stTextInput"] input:active {{
  min-height: 2.8rem;
  background: {panel_bg} !important;
  color: {text_color} !important;
  -webkit-text-fill-color: {text_color} !important;
  caret-color: {text_color} !important;
  border: 1px solid {border_color} !important;
  box-shadow: none;
  font-size: 1rem;
  opacity: 1 !important;
}}

/* Placeholder text */
[data-testid="stTextInput"] input::placeholder {{
  color: {muted_color} !important;
  -webkit-text-fill-color: {muted_color} !important;
  opacity: 1 !important;
}}

/* Browser autofill */
[data-testid="stTextInput"] input:-webkit-autofill,
[data-testid="stTextInput"] input:-webkit-autofill:hover,
[data-testid="stTextInput"] input:-webkit-autofill:focus {{
  -webkit-text-fill-color: {text_color} !important;
  caret-color: {text_color} !important;
  box-shadow: 0 0 0 1000px {panel_bg} inset !important;
}}

/* Chat composer microphone */
.st-key-chat_composer [data-testid="stAudioInput"] button {{
  min-height: 2.25rem;
  width: 2.25rem;
  height: 2.25rem;
  padding: 0;
  border-radius: 50%;
}}

.st-key-chat_composer [data-testid="stButton"] button {{
  min-height: 2.25rem;
  width: 2.25rem;
  height: 2.25rem;
  padding: 0;
}}

.st-key-chat_composer [data-testid="stAudioInput"] label {{
  display: none;
}}

.st-key-chat_composer {{
  position: fixed;
  z-index: 999;
  bottom: 1.1rem;
  left: calc(21rem + max(1rem, (100vw - 21rem - 960px) / 2));
  width: min(960px, calc(100vw - 23rem));
  background: {panel_bg};
  border: 1px solid {border_color};
  border-radius: 28px;
  padding: .45rem .7rem .4rem;
  box-shadow: 0 10px 36px rgba(0,0,0,.20);
  transition: border-color .15s ease, box-shadow .15s ease;
}}

.st-key-chat_composer:focus-within {{
  border-color: {muted_color};
  box-shadow: 0 10px 38px rgba(0,0,0,.24);
}}

.st-key-chat_composer [data-testid="stTextInput"] > div > div {{
  background: transparent;
  border: 0;
}}

.st-key-chat_composer [data-testid="stTextInput"] input {{
  min-height: 2.35rem;
}}

.st-key-chat_composer [data-testid="stAudioInput"] {{
  min-width: 0;
}}

.st-key-chat_composer button {{
  border-radius: 999px;
}}

[data-testid="stCaption"] {{
  color: {muted_color};
}}

@media (max-width: 900px) {{
  [data-testid="stMainBlockContainer"] {{
    padding-left: 1rem;
    padding-right: 1rem;
  }}

  .st-key-chat_composer {{
    left: .6rem;
    width: calc(100vw - 1.2rem);
    bottom: .5rem;
  }}
}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_retriever():
    return HybridRetriever()


@st.cache_resource
def get_response_cache():
    return ResponseCache(settings.response_cache_db, settings.response_cache_ttl,
                         settings.semantic_cache_threshold)


@st.cache_resource
def get_persistent_store():
    return PersistentStore(settings.user_database)


store = get_persistent_store()

# Authentication: the stable UUID user_id is stored in SQLite, not inferred from
# a browser session. Users sign in again after returning on another day/device.
if "authenticated_user_id" not in st.session_state:
    st.session_state.authenticated_user_id = None

if not st.session_state.authenticated_user_id:
    st.info("Sign in to continue your saved conversations, or create an account.")
    sign_in, create_account = st.tabs(["Sign in", "Create account"])
    with sign_in:
        with st.form("sign_in_form"):
            login_email = st.text_input("Email address", key="login_email")
            login_password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Sign in", type="primary")
        if submitted:
            user_id = store.authenticate(login_email, login_password)
            if user_id:
                st.session_state.authenticated_user_id = user_id
                st.session_state.current_conversation_id = store.latest_or_create_conversation(user_id)
                st.session_state.messages = store.load_messages(user_id, st.session_state.current_conversation_id)
                st.rerun()
            else:
                st.error("Email or password is incorrect.")
    with create_account:
        with st.form("create_account_form"):
            new_email = st.text_input("Email address", key="new_email")
            new_password = st.text_input("Password (minimum 10 characters)", type="password", key="new_password")
            confirm_password = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create account", type="primary")
        if submitted:
            if new_password != confirm_password:
                st.error("The passwords do not match.")
            else:
                user_id, error = store.register(new_email, new_password)
                if error:
                    st.error(error)
                else:
                    st.session_state.authenticated_user_id = user_id
                    st.session_state.current_conversation_id = store.create_conversation(user_id)
                    st.session_state.messages = []
                    st.success("Account created.")
                    st.rerun()
    st.stop()

user_id = st.session_state.authenticated_user_id
if "current_conversation_id" not in st.session_state:
    st.session_state.current_conversation_id = store.latest_or_create_conversation(user_id)
    st.session_state.messages = store.load_messages(user_id, st.session_state.current_conversation_id)

retriever = get_retriever()
response_cache = get_response_cache()

with st.sidebar:
    st.markdown("### UdayKiran AI")
    st.caption("Document-grounded assistant")
    theme_options = {"⚙️": "System", "☀️": "Light", "🌙": "Dark"}
    selected_theme_icon = st.radio(
        "Appearance",
        list(theme_options.keys()),
        index=list(theme_options.values()).index(st.session_state.ui_theme),
        horizontal=True,
        label_visibility="collapsed",
        key="appearance_selector_v2",
    )
    selected_theme = theme_options[selected_theme_icon]
    if selected_theme != st.session_state.ui_theme:
        st.session_state.ui_theme = selected_theme
        st.rerun()

    st.divider()
    st.subheader("Account")
    st.caption("Signed in. Your conversations are saved to this account.")
    if st.button("Sign out"):
        st.session_state.authenticated_user_id = None
        st.session_state.pop("current_conversation_id", None)
        st.session_state.pop("messages", None)
        st.session_state.visual_messages = {}
        st.rerun()

    st.divider()
    st.subheader("Conversations")
    conversations = store.list_conversations(user_id)
    labels = {row[0]: f"{row[1]} · {row[2]}" for row in conversations}
    if st.button("＋ New conversation", use_container_width=True):
        st.session_state.current_conversation_id = store.create_conversation(user_id)
        st.session_state.messages = []
        st.session_state.visual_messages = {}
        st.rerun()
    if conversations:
        selected_id = st.selectbox(
            "Saved conversations",
            options=[row[0] for row in conversations],
            index=next((i for i, row in enumerate(conversations)
                        if row[0] == st.session_state.current_conversation_id), 0),
            format_func=lambda value: labels.get(value, "Conversation"),
            label_visibility="collapsed",
        )
        if selected_id != st.session_state.current_conversation_id:
            st.session_state.current_conversation_id = selected_id
            st.session_state.messages = store.load_messages(user_id, selected_id)
            st.session_state.visual_messages = {}
            st.rerun()
    if st.button("Clear current conversation"):
        store.clear_conversation(user_id, st.session_state.current_conversation_id)
        st.session_state.messages = []
        st.session_state.visual_messages = {}
        st.rerun()

    st.divider()
    st.subheader("Knowledge base")
    st.caption(f"Cosine similarity threshold: {settings.similarity_threshold:.2f}")
    st.caption(f"OCR mode: {settings.ocr_mode}")
    st.caption("Visual analysis runs only when a query needs visual evidence.")
    st.caption(f"Memory: persistent account history; last {settings.chat_history_turns} turns used as model context")
    saved_memories = store.get_memories(user_id)
    with st.expander("Saved profile memory"):
        if saved_memories:
            for memory_key, memory_value in saved_memories.items():
                st.write(f"**{memory_key.replace('_', ' ').title()}:** {memory_value}")
        else:
            st.caption("No profile facts saved yet. Introduce yourself to create your first memory.")

    uploads = st.file_uploader("Upload documents", type=SUPPORTED_TYPES, accept_multiple_files=True)
    if st.button("Index uploaded documents", type="primary", disabled=not uploads):
        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        progress = st.progress(0)
        indexed, failed = [], []
        for index, upload in enumerate(uploads):
            filename = Path(upload.name).name
            destination = upload_dir / filename
            staged = upload_dir / f".staging_{filename}"
            try:
                staged.write_bytes(upload.getvalue())
                chunks = ingest_document(
                    staged, settings.chunk_size, settings.chunk_overlap,
                    settings.ocr_mode, settings.ocr_min_chars, settings.trocr_model,
                    source_name=filename
                )
                if not chunks:
                    raise ValueError("No readable text was extracted from this file.")
                staged.replace(destination)
                retriever.delete_document(filename)
                count = retriever.add_chunks(chunks)
                indexed.append(f"{filename}: {count} chunks")
            except Exception as exc:
                failed.append(f"{filename}: {exc}")
            finally:
                if staged.exists():
                    staged.unlink()
            progress.progress((index + 1) / len(uploads))
        if indexed:
            st.success("Indexed / replaced: " + "; ".join(indexed))
        for message in failed:
            st.error(message)

    st.divider()
    st.subheader("Indexed documents")
    documents = retriever.list_documents()
    if not documents:
        st.caption("No documents indexed yet.")
    for document in documents:
        left, right = st.columns([4, 1])
        left.write(f"**{document['source']}**")
        left.caption(f"{document['chunks']} chunks")
        if right.button("Delete", key=f"delete_{document['source']}"):
            deleted = retriever.delete_document(document["source"])
            stored_file = Path(settings.upload_dir) / document["source"]
            if stored_file.exists():
                stored_file.unlink()
            st.success(f"Deleted {document['source']} ({deleted} chunks).")
            st.rerun()

    st.divider()
    confirm_reset = st.checkbox("I understand this clears the entire index")
    if st.button("Reset knowledge base", disabled=not confirm_reset):
        deleted = retriever.reset()
        upload_dir = Path(settings.upload_dir)
        if upload_dir.exists():
            for file_path in upload_dir.iterdir():
                if file_path.is_file() and not file_path.name.startswith("."):
                    file_path.unlink()
        st.success(f"Knowledge base reset. Removed {deleted} indexed chunks.")
        st.rerun()

if "visual_messages" not in st.session_state:
    st.session_state.visual_messages = {}

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("I am an AI assistant. How can I help you?")
else:
    for message_index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for visual_item in st.session_state.visual_messages.get(message_index, []):
                st.image(visual_item["image"], caption=f"{visual_item['source']} · page {visual_item['page']}", use_container_width=True)

# ChatGPT-style fixed composer: type or record, then submit once.
question = ""
if "voice_input_generation" not in st.session_state:
    st.session_state.voice_input_generation = 0
if "chat_input_generation" not in st.session_state:
    st.session_state.chat_input_generation = 0
chat_input_key = f"chat_message_input_{st.session_state.chat_input_generation}"
with st.container(key="chat_composer"):
    input_col, voice_col, send_col = st.columns([7, 1.5, 1], vertical_alignment="center")
    with input_col:
        typed_question = st.text_input(
            "Message",
            placeholder="Message UdayKiran AI...",
            label_visibility="collapsed",
            key=chat_input_key,
        )
    with voice_col:
        audio_value = st.audio_input(
            "Voice",
            sample_rate=16000,
            label_visibility="collapsed",
            key=f"voice_input_{st.session_state.voice_input_generation}",
        )
    with send_col:
        send_message = st.button(
            "↑",
            type="primary",
            use_container_width=True,
            key="send_chat_message",
            disabled=not (typed_question.strip() or audio_value),
            help="Send message",
        )

if send_message:
    if audio_value and typed_question.strip():
        st.warning("Please send either a typed message or a voice recording, not both.")
    elif audio_value:
        try:
            with st.spinner("Transcribing and sending your recording..."):
                question = transcribe_audio(
                    audio_value.getvalue(),
                    audio_value.name or "recording.wav",
                    audio_value.type or "audio/wav",
                )
            if not question:
                st.warning("No speech was detected. Please record again.")
                st.session_state.voice_input_generation += 1
                st.rerun()
        except Exception as exc:
            st.error(f"Speech transcription failed: {exc}")
            question = ""
    else:
        question = typed_question.strip()
if question and question.strip():
    conversation_id = st.session_state.current_conversation_id
    history = recent_history(st.session_state.messages, settings.chat_history_turns)
    started = time.perf_counter()
    visual_query = False
    visual_images = []
    cache_kind = "bypass"
    response = ""

    with st.spinner("Checking conversation memory and preparing an answer..."):
        # Save explicit profile facts before generating a response.
        profile_facts = extract_profile_facts(question)
        for memory_key, memory_value in profile_facts.items():
            store.save_memory(user_id, memory_key, memory_value)
        memories = store.get_memories(user_id)

        if is_memory_question(question):
            previous_question = (store.last_user_question(user_id, conversation_id)
                               or store.last_user_question(user_id))
            recalled = store.search_messages(user_id, question, limit=5)
            response = format_memory_answer(question, memories, previous_question, recalled)
        elif profile_facts:
            name = profile_facts.get("name")
            if name:
                response = f"Nice to meet you, **{name}**. I'll remember your name for future conversations."
            else:
                details = "; ".join(profile_facts.values())
                response = f"I've saved this in your persistent memory: {details}"
        elif is_greeting(question):
            saved_name = memories.get("name")
            response = (f"Hello, {saved_name}! How can I help you today?"
                        if saved_name else "Hello! How can I help you today?")
        else:
            retrieval_query = build_contextual_query(question, history)
            visual_query = requires_visual_evidence(retrieval_query)
            results = retriever.search(retrieval_query, settings.retrieval_k)
            visual_images = (
                load_visual_evidence(results, settings.upload_dir, settings.visual_max_pages)
                if visual_query and results else []
            )

            if results or visual_images:
                evidence_ids = [item["id"] for item in results]
                evidence_ids.extend("visual:" + str(item["source"]) + ":" + str(item["page"])
                                    for item in visual_images)
                model_name = settings.groq_vision_model if visual_images else settings.groq_model
                scope = response_cache.scope_key(evidence_ids, history, model_name, user_id)
                query_vector = retriever.encoder.encode(
                    [retrieval_query], normalize_embeddings=True
                )[0].tolist()
                response, cache_kind = response_cache.get(retrieval_query, scope, query_vector)
                if response is None:
                    response = answer_question(question, results, visual_images, history)
                    response_cache.put(retrieval_query, scope, query_vector, response)
            elif is_document_specific(question):
                response = ("I couldn't find a sufficiently relevant passage in the indexed documents. "
                            "Check that the correct file is uploaded and indexed, or try using the document's exact terminology.")
            else:
                # No document match is not a conversation failure: answer normally,
                # while clearly distinguishing general knowledge from PDF evidence.
                response = answer_chat(question, history, memories)

    elapsed = (time.perf_counter() - started) * 1000
    caption = (f"End-to-end latency: {elapsed:.0f} ms | Cache: {cache_kind} | "
               f"Visual route: {'yes' if visual_query else 'no'}")
    user_message = {"role": "user", "content": question}
    assistant_message = {"role": "assistant", "content": response + f"\n\n_{caption}_"}
    if visual_images:
        st.session_state.visual_messages[len(st.session_state.messages) + 1] = visual_images
    store.add_message(user_id, conversation_id, "user", question)
    store.add_message(user_id, conversation_id, "assistant", assistant_message["content"])
    st.session_state.messages.extend([user_message, assistant_message])
    st.session_state.voice_input_generation += 1
    st.session_state.chat_input_generation += 1
    st.rerun()
