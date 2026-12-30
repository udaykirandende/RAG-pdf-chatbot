# AI ASSISTANT

A document-grounded AI assistant with a **FastAPI backend**, ChromaDB, Sentence Transformers, BM25 hybrid retrieval, and Groq. The legacy Streamlit interface remains available for local experimentation. The API supports authenticated users, isolated per-user document indexes, persistent conversations, and PDF, DOCX, TXT, Markdown, common image files, and optional legacy DOC ingestion.


## Engineering documentation

See [Architecture and Engineering Guide](docs/ARCHITECTURE_AND_DESIGN.md) for the system design, request lifecycle, guardrail policy, prompt-engineering approach, observability plan, technology choices, alternatives, evaluation criteria, and development sequence.

See [Local Implementation and Testing Guide](docs/LOCAL_IMPLEMENTATION_AND_TESTING.md) for the implemented deterministic routing, strict document-only behavior, API client, local setup, test commands, and remaining integration work.

## Features

- Unified chat composer supports typed questions or microphone recordings in the same input area. Stop the recording, then press **Send** once; transcription runs automatically on submission (there is no separate transcribe step).
- Whisper transcription defaults to English (`GROQ_TRANSCRIPTION_LANGUAGE=en`). Set it to `te` for Telugu or leave it blank for automatic language detection.


- PDF native text extraction with page-aware chunking
- Scanned PDF and image OCR using Tesseract
- Experimental handwritten-line OCR using TrOCR
- DOCX paragraph, heading, and table extraction
- TXT and Markdown ingestion
- Optional legacy DOC conversion through LibreOffice
- Hybrid dense + BM25 retrieval with reciprocal-rank fusion
- Configurable cosine-similarity threshold and evidence-grounded generation
- Document inventory, replacement, deletion, and full reset
- Email/password accounts with stable UUID user IDs
- Persistent SQLite conversations that can be resumed after signing in on another day
- Per-account conversation history and follow-up context
- SQLite exact-query and high-threshold semantic response cache scoped to conversation, evidence, and model
- Conditional visual-query routing: relevant PDF page images are sent to a vision-capable Groq model only when the query appears to require visual evidence
- Microphone recording with Groq Whisper speech-to-text; transcribed questions use the same chat/RAG pipeline
- Relevant PDF page images are displayed in the assistant chat response for visual questions
- Source labels with document names, page references, and DOCX section headings

## Backend architecture

FastAPI is the backend entry point. It exposes authenticated REST endpoints for account registration/login, conversations, chat, and document upload/list/delete. The API uses bearer JWTs, salted scrypt password hashes, and ownership checks for conversation access. The RAG pipeline remains in Python rather than being duplicated in a Node.js service.

Each API user receives a separate local Chroma persistence directory, upload directory, and response-cache database under `storage/users/<user_id>/`. This prevents one account's indexed documents from appearing in another account's retrieval results when running the single-instance local setup.

### Run the FastAPI backend locally

Use Python 3.11 or 3.12 and install the project requirements. Copy `.env.example` to `.env`, then set `GROQ_API_KEY` and a strong `JWT_SECRET_KEY` (at least 32 characters). Generate a key with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Start the API:

```powershell
python -m uvicorn api:app --reload
```

- API base URL: `http://127.0.0.1:8000`
- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

The login endpoint uses OAuth2 form fields: `username` is the account email and `password` is the account password. Send the returned access token as `Authorization: Bearer <token>` on protected requests. Configure `CORS_ORIGINS` with the exact deployed frontend origins; do not use a wildcard for credentialed production traffic.

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/auth/register` | Create account and return access token |
| POST | `/auth/token` | Sign in and return access token |
| GET | `/users/me` | Return authenticated account ID |
| GET / POST | `/conversations` | List or create conversations |
| GET | `/conversations/{id}/messages` | Load saved conversation |
| DELETE | `/conversations/{id}/messages` | Clear messages in an owned conversation |
| POST | `/chat` | Retrieve evidence and generate an answer |
| GET / POST / DELETE | `/documents` | List, upload, or delete the current user's documents |

Uploads are limited by `MAX_UPLOAD_MB` (25 MB by default). The API currently issues short-lived access tokens; refresh-token rotation, password reset, email verification, and account recovery are not implemented.

### Container

Build and run the API image:

```bash
docker build -t ai-assistant-api .
docker run --env-file .env -p 8000:8000 -v assistant_storage:/app/storage ai-assistant-api
```

The mounted volume is required to preserve local SQLite data, Chroma indexes, uploaded files, and cache data across container restarts.

### Production and global deployment status

**The FastAPI service is an API foundation, not yet a horizontally scalable global-production deployment.** The current implementation still uses local SQLite, local Chroma persistence, local filesystem uploads, and in-process retriever caches. It is suitable for local development and a single persistent container/VM, but multiple replicas or ephemeral serverless instances can lose data or have inconsistent indexes.

Before opening a public global service, migrate these stateful components:

1. SQLite accounts/conversations to managed PostgreSQL with schema migrations and automated backups.
2. Local uploaded files to private object storage (for example, S3-compatible storage) with signed upload/download URLs and malware/content validation.
3. Local Chroma directories to a managed/shared vector database (or a properly operated Chroma server) with tenant filters and access tests.
4. SQLite response cache to shared Redis; add rate limiting and request quotas.
5. Long-running OCR/embedding ingestion to a background worker/queue so API requests do not block during large document processing.
6. Add refresh-token rotation, email verification, password recovery, audit logs, structured monitoring, TLS, secrets management, and disaster-recovery procedures.
7. Load-test concurrent uploads and chats, verify tenant isolation across multiple workers, and test backup restoration before launch.

Do not deploy multiple API replicas against the current local SQLite/Chroma/filesystem setup. A globally reachable URL can be provided by one region, but low-latency multi-region availability requires additional infrastructure and data replication decisions.

## Architecture

Text question:
`document → extraction/OCR → chunking → embeddings + Chroma → dense + BM25 → threshold → text LLM`

Visual question:
`query intent detection → text retrieval → relevant source-page rendering → vision LLM + retrieved text → grounded answer`

Visual routing is heuristic and intentionally conservative. It detects explicit visual terms (for example, circuit, graph, diagram, plot, waveform, Bode, and root locus) and common references to shown/drawn objects. It may miss implicit visual questions or route some text questions visually. Inspect the displayed Visual route indicator.

## Windows setup

Use Python 3.11 or 3.12 for broad ML-library compatibility.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Groq API key to `.env`. The embedding model downloads on first use. Do not overwrite an existing `.env` containing your key when updating the project.

Install the Tesseract desktop application separately and add its installation folder to PATH. The Python `pytesseract` package is only a wrapper.

Run:

```powershell
python -m streamlit run app.py
```

## Supported formats

| Format | Processing |
|---|---|
| PDF | Native text extraction; Tesseract fallback for low-text scanned pages |
| DOCX | Paragraphs, heading sections, and tables via python-docx |
| DOC | Optional conversion to PDF using LibreOffice |
| TXT / MD | UTF-8 text extraction |
| PNG / JPG / JPEG / TIF / TIFF | OCR text extraction; image can also be supplied to vision for visual queries |

DOCX embedded pictures are not currently extracted as separate visual assets. Legacy DOC requires LibreOffice with `soffice` available on PATH.

## OCR modes

Set `OCR_MODE` in `.env`:

| Mode | Behavior |
|---|---|
| `auto` | Use embedded PDF text; use Tesseract if a page has fewer than `OCR_MIN_CHARS` characters |
| `off` | Extract embedded PDF text only |
| `tesseract` | Force Tesseract on every PDF page |
| `trocr` | Force experimental TrOCR handwritten-line recognition |

For handwriting mode, install optional dependencies:

```powershell
python -m pip install torch transformers
```

Then set `OCR_MODE=trocr` and restart the app. The TrOCR model downloads on first use and is CPU-capable but can be slow. The current line segmentation is heuristic; cursive writing, formulas, ruled pages, skew, tables, and complex layouts may be transcribed incorrectly. Review extracted text before relying on it.

Tesseract is primarily intended for printed text, not handwriting.

## Chat interface and microphone input

The Streamlit interface provides a ChatGPT-inspired conversation layout, a fixed message composer, and a Dark/Light appearance switch. The composer accepts either typed text or a voice recording. Stop the recording and press the send arrow; transcription runs automatically and the resulting question uses the same memory, retrieval, visual-analysis, and response-cache pipeline as typed questions. Speech transcription uses Groq `whisper-large-v3-turbo` by default; override it with `GROQ_TRANSCRIPTION_MODEL` if needed. `GROQ_TRANSCRIPTION_LANGUAGE` defaults to `en`; set it to `te` for Telugu or leave it blank for automatic detection. Audio is sent to the configured Groq transcription endpoint and is not stored as a conversation attachment.

## Conditional visual analysis

The app first retrieves text evidence. If the question is classified as visual, it renders only the retrieved PDF pages (up to `VISUAL_MAX_PAGES`) and sends those page images together with retrieved text to `GROQ_VISION_MODEL`. The relevant rendered pages are also displayed beneath the assistant's response in the active Streamlit session. Normal text questions use `GROQ_MODEL` and do not send page images.

Default vision model setting:

`GROQ_VISION_MODEL=meta-llama/llama-4-scout-17b-16e-instruct`

Model availability and image-input support depend on the provider account and can change. If Groq reports that the model is unavailable or does not accept images, choose a currently supported vision model in the Groq console and update this setting. Vision calls increase latency and token/image cost. Only PDF and standalone image uploads currently provide visual assets; DOCX pictures are not yet extracted.

The visual intent detector is keyword/phrase based, not a semantic classifier. Review the Visual route indicator and rephrase with terms such as “diagram”, “circuit”, “graph”, “plot”, or “shown” if needed.

## Retrieval threshold

`SIMILARITY_THRESHOLD` is a cosine-similarity floor from 0 to 1. Chroma cosine distance is converted using `similarity = 1 - distance`. Raising the threshold is stricter and may increase abstentions; lowering it can admit weaker evidence. Tune it on a labeled validation set. BM25-only candidates cannot bypass the dense similarity floor.

## Accounts, persistent memory, and response cache

Users create an account with an email address and password (minimum 10 characters). Each account receives a stable UUID `user_id`; passwords are stored as salted scrypt hashes, not as plaintext. Sign in with the same email and password on a later day to resume saved conversations. Each conversation has its own UUID and messages are persisted in `USER_DATABASE` (default `storage/assistant_users.sqlite3`). The latest `CHAT_HISTORY_TURNS` turns are supplied as context for follow-up questions, while the full saved conversation remains available in the chat UI. **Clear current conversation** removes messages only from that conversation; **Sign out** ends the current authenticated session.

This is local SQLite persistence. Keep the `storage/` directory and back it up to preserve accounts and conversations. If deployed to a host with ephemeral storage, configure a persistent volume or managed database. The current document index and uploaded documents are shared by the application, not isolated per account. For public production deployment, add HTTPS, rate limiting, account recovery/email verification, and a managed identity/database service.

Responses are cached in SQLite at `RESPONSE_CACHE_DB`. Exact normalized questions are checked first, followed by semantic matching using the existing embedding model. Semantic hits require `SEMANTIC_CACHE_THRESHOLD` (default `0.97`) and an identical cache scope: retrieved chunk IDs, recent conversation context, and model. This avoids reusing answers across changed evidence or unrelated conversations. Entries expire after `RESPONSE_CACHE_TTL_SECONDS` (default 24 hours). The cache database is local under `storage/` and should not be committed. A cache hit still performs retrieval and query embedding; it avoids the LLM generation call, not the entire RAG pipeline.

## Document management

- Re-uploading a file with the same filename replaces its indexed chunks after successful extraction.
- Delete removes one document's chunks and stored upload.
- Reset clears all indexed chunks and stored user uploads after confirmation.
- Chroma and uploaded files are stored under `storage/`.

## Tests and evaluation

```powershell
python -m pytest -q
python -m rag_pdf.evaluation --dataset data/evaluation_sample.json --k 5
```

The sample evaluation file is a metric fixture, not a production benchmark. Build a labeled dataset for meaningful retrieval and answer-quality evaluation.

## Known limitations

- OCR and TrOCR output are not guaranteed accurate; equations and handwriting require manual review.
- The visual route heuristic can miss implicit visual questions.
- Vision analysis is currently limited to PDF pages and standalone image uploads; DOCX embedded images are not extracted.
- DOCX citations use section headings; Word pagination is not reconstructed.
- The model-generated explanation is not proof of diagram correctness. Validate important circuit, graph, and equation interpretations.
- Source lists identify supplied evidence; they do not prove every generated claim is supported.

## Project structure

```text
.
├── app.py
├── rag_pdf/
│   ├── config.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── visual.py
│   └── evaluation.py
├── tests/
├── data/evaluation_sample.json
├── .env.example
└── requirements.txt
```

## License

MIT
