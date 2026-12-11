# RAG PDF Chatbot

A document-grounded question-answering application built as an original implementation with an evaluation-first workflow. Upload PDF files, index their text, retrieve evidence for a question, and return an answer with page-level source references.

## Features

- PDF ingestion with page metadata and configurable chunking
- Local vector search using ChromaDB and Sentence Transformers
- Optional lexical retrieval with BM25 and reciprocal-rank fusion
- Evidence-first answer generation through the Groq API
- Page-level citations and an explicit insufficient-evidence response
- Retrieval evaluation: Precision@K, Recall@K, MRR, and nDCG@K
- Answer evaluation helpers: token F1, citation precision/recall, and evidence support ratio
- Latency reporting: mean, P50, and P95
- Unit tests that run without API keys or external model downloads

## Architecture

`PDF → page extraction → chunking → embeddings/vector index → hybrid retrieval → evidence selection → grounded answer + citations`

The retrieval and evaluation layers are independently testable. The default benchmark uses a small, transparent fixture dataset; its scores validate the metric implementation and are **not** presented as production chatbot performance. Run the benchmark against your own labeled question/evidence set before publishing measured project results.

## Quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your `GROQ_API_KEY` to `.env` if you want generated answers. Retrieval and tests can run without it.

```powershell
streamlit run app.py
```

## Evaluation

Run the deterministic metric tests and sample benchmark:

```powershell
pytest -q
python -m rag_pdf.evaluation --dataset data/evaluation_sample.json --k 5
```

The report includes Precision@5, Recall@5, MRR, nDCG@5, citation precision/recall, evidence support ratio, and latency percentiles when predictions include timing data. Retrieval scores require gold evidence IDs. Answer-quality metrics require reference answers or annotated supporting claims; do not infer them from retrieval scores.

### Metric definitions

- **Precision@K:** relevant retrieved chunks divided by K.
- **Recall@K:** relevant retrieved chunks divided by all gold relevant chunks.
- **MRR:** reciprocal rank of the first relevant chunk, averaged across questions.
- **nDCG@K:** rank-sensitive gain from relevant chunks.
- **Citation precision/recall:** correctness and coverage of cited source IDs against annotated gold sources.
- **Evidence support ratio:** fraction of answer claims marked as supported by retrieved evidence in a human-annotated evaluation file.
- **P50/P95 latency:** median and 95th-percentile measured request duration.

## Configuration

See `.env.example` for model, embedding, chunking, and retrieval settings. The application stores its local Chroma index under `./storage/chroma` and uploaded files under `./storage/uploads`.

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

## Limitations

- Scanned PDFs require OCR; this version extracts embedded text only.
- Model-generated answers depend on the configured provider and network access.
- The sample evaluation set is a software fixture, not a statistically representative benchmark.
- Human review is still required to assess factual faithfulness and citation correctness on a real corpus.

## License

MIT
