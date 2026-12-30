# Local implementation and verification guide

This guide describes the backend changes on `feat/guardrails-observability-docs`. It distinguishes implemented code from work that still depends on reconciling the local Streamlit working tree.

## Implemented in this branch

- `rag_pdf/intent.py`: exact-match deterministic routing for greetings, acknowledgements, closings and a small set of social exchanges. Ambiguous or technical messages default to the knowledge route.
- `rag_pdf/policy.py`: deterministic input policy checks for obvious instruction overrides, secret extraction, cross-user data requests and unsupported tool requests.
- `api.py`: conversational turns return predefined responses without calling retrieval or Groq; memory/profile recall remains deterministic; every other query uses the authenticated user's document index and abstains if no evidence is returned. The previous general-knowledge `answer_chat` fallback has been removed.
- `api.py`: response metadata includes `route` and `llm_called`; Logfire instruments FastAPI and records request latency, route, cache path, retrieval count and generation/retrieval spans.
- `rag_pdf/api_client.py`: HTTP client methods for authentication, conversations, chat and document operations. This is the intended Streamlit-to-FastAPI boundary.
- Tests cover deterministic routing, prompt-policy checks, no-retrieval acknowledgements and no-evidence abstention.

## Not yet complete

1. **Streamlit migration:** `app.py` has local uncommitted UI changes in the developer's working tree. This branch intentionally does not replace it. Once those changes are pushed and reconciled, migrate its sign-in, conversation, upload, delete and chat actions to `AssistantAPIClient`. Remove direct imports of `HybridRetriever`, `answer_question`, `ingest_document`, and `PersistentStore` from the UI only after every corresponding feature uses the API.
2. **NeMo Guardrails:** The current implementation adds deterministic Python policy checks as the hard baseline. NeMo Guardrails is not yet wired into the request lifecycle. Add it only with a pinned version, tested configuration and explicit fail-open/fail-closed behavior; do not represent the regex checks as a complete jailbreak detector.
3. **Token-level cost accounting:** This API reports whether generation was invoked, cache path and latency. Exact provider token usage and currency cost still need to be returned from the Groq generation layer. Do not infer token cost from character counts.
4. **End-to-end performance:** No latency or cost improvement is claimed until the same local evaluation set is run before and after these changes.

## Local setup

Use Python 3.11–3.13. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create or update `.env` with:

```dotenv
JWT_SECRET_KEY=replace-with-a-random-secret-at-least-32-characters
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-120b
LOGFIRE_TOKEN=
```

Leave `LOGFIRE_TOKEN` empty for local-only logging. Never commit real secrets.

Start the API:

```powershell
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/docs` and verify `GET /health`. Streamlit remains on port 8501; until the app migration is completed, the current local UI may still use its previous direct-service path.

## Verify the new routing

Run:

```powershell
pytest -q tests/test_intent.py tests/test_policy.py tests/test_api.py
```

Expected behavior:
- `Hello!`, `Thank you!` and `Goodbye` return a deterministic response. The API response has `llm_called: false` and `route: deterministic_conversation`.
- `Thanks, explain hybrid retrieval` is a knowledge query, not a social response.
- A technical question with no retrieved evidence returns a document-scope abstention with `llm_called: false`.
- A relevant technical question can invoke Groq only after retrieval returns evidence.
- Exact/semantic answer-cache hits avoid another Groq generation call.

## Measure rather than assume

For each fixed evaluation run, record:
- Mean, P50 and P95 end-to-end latency.
- Number of requests routed to deterministic conversation.
- Number of retrievals, cache hits and LLM generations.
- Groq prompt/completion tokens and actual provider cost once usage metadata is exposed.
- Retrieval Precision@K, Recall@K, MRR and nDCG@K.
- Abstention accuracy and answer/citation quality.

Compare the same questions, documents, model, machine and concurrency settings. Do not claim the project meets a latency or cost target until those measurements are recorded.
