# RAG PDF Chatbot

A document-grounded question-answering application built with Streamlit, ChromaDB, Sentence Transformers, BM25 hybrid retrieval, and Groq. Upload PDFs, index their text, retrieve evidence, and generate answers with deterministic source references.

## Features

- Native PDF text extraction with page metadata and configurable chunking
- Automatic OCR fallback for scanned pages using Tesseract
- Experimental handwritten-line recognition using Microsoft's TrOCR handwritten model
- Local vector search using ChromaDB and Sentence Transformers
- Hybrid dense + BM25 retrieval with reciprocal-rank fusion
- Configurable cosine-similarity threshold to reject weak evidence
- Document inventory, individual document deletion, replacement, and full knowledge-base reset
- Evidence-first Groq answer generation with application-generated source lists
- Offline evaluation: Precision@K, Recall@K, MRR, nDCG@K, citation metrics, token F1, evidence support ratio, and latency percentiles

## Architecture

`PDF → native extraction / OCR → page-aware chunking → embeddings + Chroma → dense + BM25 retrieval → cosine threshold → grounded generation + source list`

## Quick start (Windows PowerShell)

Use Python 3.11 or 3.12 for the broadest compatibility with the ML dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your `GROQ_API_KEY` to `.env` to enable answer generation. The embedding model downloads on first use.

Install the Tesseract OCR application separately and ensure `tesseract.exe` is on PATH. The Python `pytesseract` package is only a wrapper; it does not install the OCR executable.

Run the app:

```powershell
streamlit run app.py
```

## OCR modes

Set `OCR_MODE` in `.env`:

| Mode | Behavior |
|---|---|
| `auto` | Use embedded text when available; if a page has fewer than `OCR_MIN_CHARS`, render it and run Tesseract. |
| `off` | Extract embedded PDF text only. |
| `tesseract` | Force Tesseract OCR on every page (printed text). |
| `trocr` | Force experimental TrOCR handwritten-line recognition on every page. |

### Optional handwriting dependencies

TrOCR is a large transformer model and requires a first-time model download. Install the optional packages in the active virtual environment:

```powershell
pip install torch transformers
```

Then set `OCR_MODE=trocr` in `.env` and restart Streamlit. The model is CPU-capable but can be slow and memory-intensive. This implementation uses a simple horizontal line-segmentation heuristic before recognition. Handwriting quality, page layout, ruled lines, skew, and image quality affect accuracy. Review extracted text before relying on it; this is not guaranteed transcription.

For scanned printed documents, use `OCR_MODE=auto` and install the Tesseract desktop application. Native-text PDFs do not need OCR.

## Retrieval threshold

`SIMILARITY_THRESHOLD` is a cosine-similarity floor in the range 0–1. Chroma returns cosine distance, so the application converts it using `similarity = 1 - distance`. A candidate must meet the configured floor to be sent to generation. Raising the threshold is stricter and can increase false abstentions; lowering it can admit weaker evidence. Tune it on a labeled validation set rather than assuming 0.25 is universally optimal.

The hybrid retriever fuses dense and BM25 ranks with reciprocal-rank fusion. The threshold is applied to candidates that have a dense similarity score; BM25-only candidates cannot bypass the threshold.

## Document management

- Re-uploading a PDF with the same filename replaces its indexed chunks after successful extraction.
- Use the sidebar's **Delete** action to remove one document and its vectors.
- Use **Reset knowledge base** to clear all indexed vectors and uploaded PDFs. The reset requires an explicit confirmation checkbox.
- The Chroma index and uploaded files are stored under `storage/`.

## Evaluation

Run:

```powershell
pytest -q
python -m rag_pdf.evaluation --dataset data/evaluation_sample.json --k 5
```

The default sample is a small metric fixture, not a production benchmark. Build a labeled question/evidence set for meaningful retrieval evaluation. Citation metrics ignore rows where both predicted and gold citations are empty so missing citations cannot inflate scores. Citation normalization handles non-breaking spaces.

## Limitations

- TrOCR handwriting recognition is experimental; complex page layouts, tables, cursive writing, and poor scans may be transcribed incorrectly.
- Tesseract is intended primarily for printed text, not handwriting.
- OCR adds ingestion time and requires local model/system dependencies.
- Similarity thresholds trade off retrieval precision and recall and require validation-set tuning.
- Source lists identify the retrieved evidence supplied to the model; they do not prove every generated claim is supported. Human evaluation is still required.
- Token F1 measures lexical overlap, not semantic correctness.

## Project structure

```text
.
├── app.py
├── rag_pdf/
│   ├── config.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── generation.py
│   └── evaluation.py
├── tests/
├── data/evaluation_sample.json
├── .env.example
└── requirements.txt
```

## License

MIT
