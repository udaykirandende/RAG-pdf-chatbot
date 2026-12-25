# AI ASSISTANT

A document-grounded question-answering application built with Streamlit, ChromaDB, Sentence Transformers, BM25 hybrid retrieval, and Groq. It supports PDF, DOCX, TXT, Markdown, common image files, and optional legacy DOC conversion.

## Features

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
- Source labels with document names, page references, and DOCX section headings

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

## Conditional visual analysis

The app first retrieves text evidence. If the question is classified as visual, it renders only the retrieved PDF pages (up to `VISUAL_MAX_PAGES`) and sends those page images together with retrieved text to `GROQ_VISION_MODEL`. Normal text questions use `GROQ_MODEL` and do not send page images.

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
