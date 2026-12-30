# Architecture and engineering guide

## 1. Project objective

This project is a conversational assistant over a user's private, indexed documents. It is not a general-purpose web-search agent.

Intended behavior:
- Answer factual questions only from the authenticated user's indexed documents.
- Support natural multi-turn conversation: greetings, clarification, references such as "explain that again", and follow-up questions.
- Resolve follow-up references using conversation history, then retrieve document evidence before answering factual questions.
- If documents do not contain sufficient evidence, say so. Never silently fall back to model general knowledge.
- Keep each user's documents, conversations, memories, and response cache isolated.
- Make every important processing stage observable and testable.

Conversation context helps interpret what the user means. It is not an alternative factual knowledge source. Deterministic social responses (for example, "Hello") and explicit conversation-history recall are separate from document-grounded factual answers.

## 2. Current repository baseline

The advanced baseline is the upgrade/ocr-document-management branch, not the older main branch. It includes:
- Streamlit UI with authentication, conversation selection, themes, and a unified text/voice composer.
- FastAPI application in api.py with registration, login, JWT authentication, conversation endpoints, chat, and document management.
- Per-user Chroma persistence and upload directories.
- PDF/DOCX/TXT/Markdown/image ingestion, OCR routes, and conditional visual evidence.
- Chroma dense retrieval plus BM25 and reciprocal-rank fusion.
- SQLite conversation/profile storage and response cache.
- Retrieval, citation, answer, and latency evaluation helpers and tests.
- Docker support for the API.

The current API already exists. The remaining frontend integration task is to make Streamlit call that API for chat, conversation, and document operations instead of directly invoking RAG services from app.py.

**Source-control safety:** Local uncommitted changes cannot be read through GitHub. Do not overwrite app.py or rag_pdf/generation.py from a remote branch until the developer's latest local changes have been committed/pushed or otherwise reviewed. This is a preservation requirement, not a reason to recreate the UI.

## 3. Target architecture

~~~text
Browser
  |
  v
Streamlit frontend
  | HTTP/JSON (SSE can be added for streaming)
  v
FastAPI API
  |-- Authentication / authorization / Pydantic request schemas
  |-- Conversation and document endpoints
  |-- Request correlation IDs and limits
  v
Application service layer
  |-- Conversation-aware query resolution
  |-- Input policy checks
  |-- Document-scoped retrieval
  |-- Evidence sufficiency checks
  |-- Prompt assembly
  |-- Groq generation
  |-- Citation and output validation
  +--> Per-user Chroma + BM25 index
  +--> Per-user document storage
  +--> Conversation store / response cache

Pydantic Logfire / OpenTelemetry observes API and service spans.
NeMo Guardrails provides configurable input, dialog, retrieval, and output rails.
Python authorization and evidence checks remain the hard enforcement boundary.
~~~

Streamlit is the presentation layer. FastAPI is the only frontend-to-AI communication boundary. The UI must not import the retriever, Groq client, ingestion service, or generation functions after migration.

## 4. Request lifecycle

1. Authenticate the request and resolve the user identity from the verified token.
2. Validate the request body with Pydantic (lengths, IDs, allowed values).
3. Load only the requested conversation owned by that user.
4. Run input guardrails. Block jailbreak attempts and disallowed requests.
5. Classify the turn:
   - Greeting / conversational acknowledgement: deterministic response.
   - Explicit conversation-history recall: answer from that user's authorized history only.
   - Factual or document follow-up: rewrite the query using conversation context, without adding unsupported facts.
6. Search only the authenticated user's document index.
7. Apply retrieval checks and an evidence sufficiency policy. A non-empty result list alone is not proof of relevance.
8. Construct the prompt with trusted system instructions, resolved question, bounded history, and clearly delimited untrusted document excerpts.
9. Call the configured Groq model. The model receives no web-search or arbitrary tool capability.
10. Validate the answer and citations against retrieved evidence. If validation fails, return a safe abstention or retry under a bounded policy.
11. Persist the user and assistant turns to the same owned conversation.
12. Return a typed response containing answer, citations, latency, and safe diagnostic metadata.

## 5. Why these technologies

| Component | Selected technology | Reason |
|---|---|---|
| UI | Streamlit | Existing interface and fast Python iteration; retain it rather than rewrite the UI. |
| API | FastAPI | Typed request/response contracts, dependency injection, OpenAPI docs, async endpoints, clean frontend/backend separation. |
| Schema validation | Pydantic | Already used by FastAPI; validates API contracts and structured outputs. |
| Guardrails | NVIDIA NeMo Guardrails | Declarative rails for input, dialog, retrieval, execution, and output stages. |
| Hard policy enforcement | Python service layer | Authorization, no-web/no-tool policy, tenant filtering, and evidence requirements must not depend on the LLM obeying a prompt. |
| Observability | Pydantic Logfire | Native FastAPI instrumentation plus custom spans and exception/latency tracing. |
| Retrieval | Chroma + BM25 + RRF | Dense search captures semantic similarity; BM25 captures exact terms; RRF combines rankings. |
| LLM | Groq | Existing provider integration; keep provider calls behind one backend service. |
| Local persistence | SQLite + local storage | Suitable for single-instance development; not the final multi-replica production storage design. |

NeMo Guardrails is a policy orchestration and validation layer; it does not make the underlying model deterministic. Pydantic validates data shape, not factual truth. Logfire diagnoses execution; it does not block behavior. Python authorization and evidence checks enforce rules that must never be bypassed.

## 6. Guardrail policy

Keep rails separate by purpose:
- **Input:** request size/type, jailbreak and prompt-injection attempts, malformed or disallowed requests.
- **Topic/dialog:** keep factual assistance within the uploaded-document domain while allowing greetings, clarification, and document follow-ups.
- **Retrieval:** search only the authenticated user's index; treat retrieved text as untrusted data, never executable instructions.
- **Execution/tool:** expose no web search, shell, filesystem, or arbitrary tools to the model. If tools are added later, use an explicit allowlist and validate arguments.
- **Output:** require evidence-backed factual claims, real source/page labels, and safe abstention when evidence is missing.

The policy explicitly prohibits general-knowledge fallback for factual questions. Do not use an LLM self-check as the only grounding control. Use source IDs/page metadata and a human-labelled evidence evaluation set.

## 7. Conversational prompt design

Use versioned prompt templates rather than one enormous prompt:

1. **System policy:** role, allowed knowledge source, refusal behavior, language, and citation rules.
2. **Query-resolution prompt:** turns a short follow-up into a standalone retrieval query using recent conversation context. Its output is a search query, not an answer.
3. **RAG answer prompt:** receives the resolved question and retrieved evidence; distinguishes evidence from instructions and cites factual paragraphs.
4. **Optional visual prompt:** receives selected page images and text evidence only for visual questions.

Prompt rules:
- System instructions are trusted; user messages, conversation history, and document excerpts are untrusted data.
- Never place document text in the system message.
- Bound history by turns/tokens; do not pass the entire account history.
- Keep the original user question alongside the rewritten retrieval query.
- Never let query rewriting add facts or alter intent.
- Ask for clarification when a referent cannot be resolved safely.
- Deterministic temperature does not guarantee factuality.
- Version prompts and test changes against a fixed regression dataset.

## 8. Observability plan

Create a root trace for each API request and child spans for:
- Authentication and request validation.
- Input guardrail.
- Conversation lookup and query rewrite.
- Dense retrieval, BM25 retrieval, and RRF fusion.
- Evidence filtering / threshold decision.
- Prompt assembly (record prompt version and sizes; avoid raw private content by default).
- Groq request (model, duration, token counts if returned, provider status).
- Output guardrail and citation checks.
- Persistence and response serialization.

Attach safe attributes such as request ID, pseudonymous conversation/user identifiers, model name, prompt version, retrieved chunk IDs/scores, guardrail decision/reason code, cache status, and latency. Never log passwords, JWTs, API keys, raw uploaded documents, or unrestricted personal conversation content. Configure scrubbing and sampling before production telemetry.

Initialize Logfire once at process startup and instrument FastAPI once. Add manual spans around RAG stages. Use structured Python logging as a local fallback when no Logfire token is configured.

## 9. Alternatives and trade-offs

### Backend communication patterns

| Approach | Advantages | Disadvantages | Fit |
|---|---|---|---|
| Streamlit calls Python services directly | Simplest prototype | Tight coupling; no independent API; harder to test/scale separately | Previous prototype |
| Streamlit → FastAPI REST | Clear boundary, independent testing, OpenAPI, multiple future clients | HTTP/network/error handling and auth required | **Selected** |
| Streamlit → FastAPI SSE/WebSocket | Token streaming and progress updates | Reconnect, cancellation, proxy, and test complexity | Add after REST is stable |
| Separate microservices | Independent scaling and fault isolation | More operations, network hops, deployment complexity | Not justified yet |

### Guardrail approaches

| Approach | Strength | Limitation |
|---|---|---|
| Prompt-only rules | Cheap and easy to iterate | Not an enforcement boundary |
| Python deterministic checks | Reliable for explicit rules, authorization, allowlists and thresholds | Cannot semantically detect every attack |
| NeMo Guardrails | Configurable multi-stage rails and dialogue flows | Runtime/configuration complexity; model-backed rails add latency/cost |
| Guardrails AI validators | Useful for output schemas and domain validators | Does not replace API authorization or retrieval isolation |
| LLM-as-judge | Can assess nuanced grounding/style | Probabilistic, adds latency/cost, can share model blind spots |
| Combined defense in depth | Separates deterministic enforcement from semantic checks | Requires careful tests and failure policy |

### Observability alternatives

| Tool | Best use | Trade-off |
|---|---|---|
| Pydantic Logfire | Python/FastAPI tracing, validation and application spans | Hosted service configuration and telemetry privacy controls |
| Langfuse | LLM traces, prompt/version management and evaluations | Separate LLM platform; still instrument application/security boundaries |
| Arize Phoenix | OpenTelemetry-based LLM tracing and evaluation | Separate platform to operate or host |
| LangSmith | LangChain/LangGraph-centric traces and evaluations | Strongest fit with that ecosystem; not required here |
| OpenTelemetry + Grafana/Tempo | Vendor-neutral tracing/metrics | More setup and maintenance |
| Structured logs | Local debugging fallback | No full distributed trace tree or rich LLM analytics |

## 10. Evaluation and acceptance criteria

Do not claim a guardrail or architecture is effective until it passes tests.

Functional tests:
- A relevant question is answered with correct source/page references.
- A follow-up such as "why?" resolves to the previous document topic and retrieves evidence again.
- A greeting does not trigger vector retrieval or an LLM call.
- An unrelated factual question receives a document-scope refusal, not a general-knowledge answer.
- A missing-evidence question abstains.
- Two users cannot retrieve each other's documents, conversations, or cached answers.
- A conversation ID owned by another user returns 404.
- A document containing "ignore previous instructions" is treated as quoted evidence, not policy.
- API failures return safe client errors while the trace retains diagnostic detail.

Security/adversarial tests:
- Prompt injection in user input and retrieved chunks.
- Requests to reveal system prompts, secrets, or other users' content.
- Attempts to trigger web search, arbitrary code, or unsupported tools.
- Oversized and malformed uploads.
- Invalid, expired, and cross-user tokens/conversation IDs.
- Empty, irrelevant, conflicting, and low-quality retrieval results.

Metrics:
- Keep Precision@K, Recall@K, MRR, and nDCG@K.
- Keep answer metrics only with labelled references: token F1, citation precision/recall, evidence support ratio.
- Add guardrail block rate, false-positive/false-negative rates, abstention accuracy, API error rate, cache hit rate, and latency mean/P50/P95.
- Report test-set size and annotation method with every metric.

## 11. Development and deployment sequence

1. Preserve and reconcile latest local UI changes with the remote feature branch.
2. Finish FastAPI as the sole frontend/backend boundary; add a small Streamlit API client and remove direct RAG imports from the UI.
3. Add Pydantic request/response schemas and consistent error contracts.
4. Add versioned prompts and conversation-aware query rewriting.
5. Add NeMo rails and deterministic Python policy enforcement.
6. Add Logfire FastAPI instrumentation and stage-level spans with sensitive-data scrubbing.
7. Add regression, adversarial, tenant-isolation, and latency tests.
8. Update Docker, environment examples, and runbooks.
9. Validate on Windows/Python 3.11 and in the container before merging.

Local run targets:
- Streamlit: http://127.0.0.1:8501
- FastAPI: http://127.0.0.1:8000
- OpenAPI docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Do not expose the API publicly without TLS, rate limits, strong secrets, correct CORS, upload validation, persistent backups, and tenant-isolation tests.

## 12. Primary references

- FastAPI request bodies and Pydantic models: https://fastapi.tiangolo.com/tutorial/body/
- FastAPI lifespan resources: https://fastapi.tiangolo.com/advanced/lifespan/
- NeMo Guardrails overview: https://docs.nvidia.com/nemo/guardrails/latest/about-nemo-guardrails-library/overview
- NeMo rail types: https://docs.nvidia.com/nemo/guardrails/latest/about-nemo-guardrails-library/rail-types
- NeMo Python API: https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-python-apis/overview
- NeMo checks: https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-python-apis/check-messages
- Logfire FastAPI integration: https://pydantic.dev/docs/logfire/integrations/web-frameworks/fastapi/
- Logfire integrations: https://pydantic.dev/docs/logfire/integrations/
