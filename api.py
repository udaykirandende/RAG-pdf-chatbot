"""FastAPI backend for the document-grounded AI assistant.

Run locally with:
    uvicorn api:app --reload
"""
from __future__ import annotations

import logging
from contextlib import nullcontext
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr, Field

from rag_pdf.config import settings
from rag_pdf.generation import answer_question
from rag_pdf.ingestion import ingest_document
from rag_pdf.memory import (build_contextual_query, recent_history, is_memory_question,
                            is_greeting, extract_profile_facts, format_memory_answer)
from rag_pdf.persistent_store import PersistentStore
from rag_pdf.response_cache import ResponseCache
from rag_pdf.retrieval import HybridRetriever
from rag_pdf.visual import load_visual_evidence, requires_visual_evidence
from rag_pdf.intent import classify_conversation_intent, conversation_response
from rag_pdf.policy import inspect_user_input

JWT_SECRET = os.getenv("JWT_SECRET_KEY", "")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "60"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
ALLOWED_ORIGINS = [item.strip() for item in os.getenv(
    "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
).split(",") if item.strip()]
SUPPORTED_TYPES = {".pdf", ".docx", ".doc", ".txt", ".md", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

if not JWT_SECRET or len(JWT_SECRET) < 32:
    raise RuntimeError("Set JWT_SECRET_KEY to a random secret of at least 32 characters.")

logger = logging.getLogger("ai_assistant.api")

app = FastAPI(
    title="AI Assistant API",
    description="Authenticated document RAG, conversation history, and document management.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# Optional Logfire instrumentation. Local execution does not require a token.
try:
    import logfire
    logfire.configure(send_to_logfire="if-token-present")
    logfire.instrument_fastapi(app)
except ImportError:
    logfire = None
    logger.info("Logfire is not installed; using local structured logging.")

store = PersistentStore(settings.user_database)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")
_retrievers: dict[str, HybridRetriever] = {}
_caches: dict[str, ResponseCache] = {}


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=120)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=12000)
    conversation_id: str | None = None


def _token_for(user_id: str) -> str:
    expires = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_MINUTES)
    return jwt.encode({"sub": user_id, "exp": expires}, JWT_SECRET, algorithm=JWT_ALGORITHM)


def current_user(token: str = Depends(oauth2_scheme)) -> str:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired access token.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_id = payload.get("sub")
        if not user_id:
            raise unauthorized
        return str(user_id)
    except jwt.PyJWTError:
        raise unauthorized


def _user_root(user_id: str) -> Path:
    # User IDs come from the authenticated database record, never from request paths.
    return Path("storage") / "users" / user_id


def _retriever(user_id: str) -> HybridRetriever:
    if user_id not in _retrievers:
        root = _user_root(user_id)
        _retrievers[user_id] = HybridRetriever(persist_dir=str(root / "chroma"))
    return _retrievers[user_id]


def _cache(user_id: str) -> ResponseCache:
    if user_id not in _caches:
        path = _user_root(user_id) / "response_cache.sqlite3"
        _caches[user_id] = ResponseCache(
            str(path), settings.response_cache_ttl, settings.semantic_cache_threshold
        )
    return _caches[user_id]


def _owned_messages(user_id: str, conversation_id: str) -> list[dict]:
    try:
        return store.load_messages(user_id, conversation_id)
    except PermissionError:
        raise HTTPException(status_code=404, detail="Conversation not found.")


@app.get("/health")
def health():
    return {"status": "ok", "service": "ai-assistant-api"}


@app.post("/auth/register", response_model=TokenResponse, status_code=201)
def register(payload: RegisterRequest):
    user_id, error = store.register(str(payload.email), payload.password)
    if error:
        raise HTTPException(status_code=409 if "already exists" in error else 400, detail=error)
    return TokenResponse(access_token=_token_for(user_id), expires_in=ACCESS_TOKEN_MINUTES * 60)


@app.post("/auth/token", response_model=TokenResponse)
def login(form: OAuth2PasswordRequestForm = Depends()):
    user_id = store.authenticate(form.username, form.password)
    if not user_id:
        raise HTTPException(
            status_code=401, detail="Email or password is incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenResponse(access_token=_token_for(user_id), expires_in=ACCESS_TOKEN_MINUTES * 60)


@app.get("/users/me")
def me(user_id: str = Depends(current_user)):
    return {"user_id": user_id}


@app.get("/memory")
def get_memory(user_id: str = Depends(current_user)):
    return {"user_id": user_id, "memories": store.get_memories(user_id)}


@app.get("/conversations")
def list_conversations(user_id: str = Depends(current_user)):
    rows = store.list_conversations(user_id)
    return [
        {"conversation_id": row[0], "title": row[1], "updated_at": row[2]}
        for row in rows
    ]


@app.post("/conversations", status_code=201)
def create_conversation(
    payload: ConversationCreate, user_id: str = Depends(current_user)
):
    conversation_id = store.create_conversation(user_id, payload.title)
    return {"conversation_id": conversation_id, "title": payload.title}


@app.get("/conversations/{conversation_id}/messages")
def get_messages(conversation_id: str, user_id: str = Depends(current_user)):
    return {"conversation_id": conversation_id, "messages": _owned_messages(user_id, conversation_id)}


@app.delete("/conversations/{conversation_id}/messages")
def clear_messages(conversation_id: str, user_id: str = Depends(current_user)):
    try:
        store.clear_conversation(user_id, conversation_id)
    except PermissionError:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"cleared": True, "conversation_id": conversation_id}


@app.post("/chat")
def chat(payload: ChatRequest, user_id: str = Depends(current_user)):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    conversation_id = payload.conversation_id or store.latest_or_create_conversation(user_id)
    messages = _owned_messages(user_id, conversation_id)
    history = recent_history(messages, settings.chat_history_turns)
    started = time.perf_counter()
    cache_kind = "bypass"
    route = "knowledge"
    llm_called = False
    visual_images = []
    results = []
    visual_query = False

    try:
        profile_facts = extract_profile_facts(question)
        for memory_key, memory_value in profile_facts.items():
            store.save_memory(user_id, memory_key, memory_value)
        memories = store.get_memories(user_id)

        # Hard policy checks precede all model calls.
        policy_decision = inspect_user_input(question)
        if not policy_decision.allowed:
            response = policy_decision.message
            route = "policy_block"
            cache_kind = "policy_block"
        elif is_memory_question(question):
            previous_question = (store.last_user_question(user_id, conversation_id)
                               or store.last_user_question(user_id))
            recalled = store.search_messages(user_id, question, limit=5)
            response = format_memory_answer(question, memories, previous_question, recalled)
            route = "conversation_memory"
        elif profile_facts:
            name = profile_facts.get("name")
            if name:
                response = f"Nice to meet you, {name}. I'll remember your name for future conversations."
            else:
                details = "; ".join(profile_facts.values())
                response = f"I've saved this in my persistent memory: {details}"
            route = "profile_memory"
        else:
            intent = classify_conversation_intent(question)
            if intent != "knowledge":
                response = conversation_response(intent, memories)
                route = "deterministic_conversation"
                cache_kind = "deterministic"
            else:
                # All remaining requests are knowledge requests. They must be
                # answered from this user's documents or explicitly abstained.
                retrieval_query = build_contextual_query(question, history)
                visual_query = requires_visual_evidence(retrieval_query)
                retriever = _retriever(user_id)
                cache = _cache(user_id)
                with (logfire.span("rag.retrieval", top_k=settings.retrieval_k) if logfire is not None else nullcontext()):
                    results = retriever.search(retrieval_query, settings.retrieval_k)
                user_uploads = _user_root(user_id) / "uploads"
                visual_images = (
                    load_visual_evidence(results, user_uploads, settings.visual_max_pages)
                    if visual_query and results else []
                )

                if results or visual_images:
                    evidence_ids = [item["id"] for item in results]
                    evidence_ids.extend(
                        "visual:" + str(item["source"]) + ":" + str(item["page"])
                        for item in visual_images
                    )
                    model_name = settings.groq_vision_model if visual_images else settings.groq_model
                    scope = cache.scope_key(evidence_ids, history, model_name, user_id)
                    query_vector = retriever.encoder.encode(
                        [retrieval_query], normalize_embeddings=True
                    )[0].tolist()
                    response, cache_kind = cache.get(retrieval_query, scope, query_vector)
                    if response is None:
                        llm_called = True
                        with (logfire.span("llm.generation", model=model_name, evidence_chunks=len(results)) if logfire is not None else nullcontext()):
                            response = answer_question(question, results, visual_images, history)
                        cache.put(retrieval_query, scope, query_vector, response)
                else:
                    response = (
                        "I couldn't find sufficient supporting evidence in your indexed documents. "
                        "Please upload the relevant document or ask a question covered by your knowledge base."
                    )
                    cache_kind = "no_evidence"
                    route = "document_abstention"

    except Exception:
        logger.exception("Chat request failed for user %s", user_id)
        raise HTTPException(status_code=502, detail="Assistant processing failed. Check server logs.")

    elapsed_ms = round((time.perf_counter() - started) * 1000)
    if logfire is not None:
        logfire.info(
            "chat request completed", latency_ms=elapsed_ms, route=route,
            cache_kind=cache_kind, llm_called=llm_called,
            retrieved_chunks=len(results), visual_route=bool(visual_images),
        )
    response += (
        f"\n\n_End-to-end latency: {elapsed_ms} ms | Cache: {cache_kind} | "
        f"Visual route: {'yes' if visual_query else 'no'}_"
    )
    store.add_message(user_id, conversation_id, "user", question)
    store.add_message(user_id, conversation_id, "assistant", response)
    return {
        "conversation_id": conversation_id,
        "answer": response,
        "latency_ms": elapsed_ms,
        "cache": cache_kind,
        "visual_route": bool(visual_images),
        "sources": [item.get("metadata", {}).get("source") for item in results],
        "memory_used": is_memory_question(question) or bool(profile_facts),
        "route": route,
        "llm_called": llm_called,
    }


@app.post("/documents", status_code=201)
def upload_document(
    file: UploadFile = File(...), user_id: str = Depends(current_user)
):
    original_name = Path(file.filename or "upload").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported document format.")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    user_root = _user_root(user_id)
    upload_dir = user_root / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_source = f"{uuid.uuid4().hex}_{original_name}"
    destination = upload_dir / safe_source
    destination.write_bytes(content)
    try:
        chunks = ingest_document(
            destination, settings.chunk_size, settings.chunk_overlap,
            settings.ocr_mode, settings.ocr_min_chars, settings.trocr_model,
            source_name=safe_source,
        )
        if not chunks:
            raise ValueError("No readable text was extracted from this file.")
        count = _retriever(user_id).add_chunks(chunks)
    except Exception:
        destination.unlink(missing_ok=True)
        logger.exception("Document ingestion failed for user %s", user_id)
        raise HTTPException(status_code=422, detail="Document ingestion failed. Check server logs.")
    return {
        "document_id": safe_source,
        "filename": original_name,
        "chunks_indexed": count,
    }


@app.get("/documents")
def list_documents(user_id: str = Depends(current_user)):
    return _retriever(user_id).list_documents()


@app.delete("/documents/{document_id}")
def delete_document(document_id: str, user_id: str = Depends(current_user)):
    # Only accept the opaque source ID returned by this API.
    if Path(document_id).name != document_id or not document_id.endswith(tuple(SUPPORTED_TYPES)):
        raise HTTPException(status_code=400, detail="Invalid document ID.")
    root = _user_root(user_id) / "uploads"
    deleted = _retriever(user_id).delete_document(document_id)
    (root / document_id).unlink(missing_ok=True)
    return {"document_id": document_id, "chunks_deleted": deleted}
