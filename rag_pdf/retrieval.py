from collections import defaultdict
from pathlib import Path
from rank_bm25 import BM25Okapi
import chromadb
from sentence_transformers import SentenceTransformer
from .config import settings

class HybridRetriever:
    """Dense Chroma retrieval fused with BM25 using reciprocal-rank fusion."""
    def __init__(self, persist_dir: str | None = None, model_name: str | None = None):
        self.client = chromadb.PersistentClient(path=persist_dir or settings.chroma_dir)
        self.collection = self.client.get_or_create_collection(
            "pdf_evidence", metadata={"hnsw:space": "cosine"}
        )
        self.encoder = SentenceTransformer(model_name or settings.embedding_model)
        self._bm25 = None
        self._bm25_ids: list[str] = []
        self._bm25_docs: list[dict] = []

    def add_chunks(self, chunks) -> int:
        if not chunks:
            return 0
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{"source": c.source, "page": c.page} for c in chunks]
        vectors = self.encoder.encode(docs, normalize_embeddings=True).tolist()
        # Chroma upsert makes repeated uploads idempotent by chunk ID.
        self.collection.upsert(ids=ids, documents=docs, metadatas=metas,
                               embeddings=vectors)
        self._rebuild_lexical_index()
        return len(chunks)

    def _rebuild_lexical_index(self):
        records = self.collection.get(include=["documents", "metadatas"])
        self._bm25_ids = records["ids"]
        self._bm25_docs = [
            {"id": i, "text": d, "metadata": m}
            for i, d, m in zip(records["ids"], records["documents"], records["metadatas"])
        ]
        tokens = [d["text"].lower().split() for d in self._bm25_docs]
        self._bm25 = BM25Okapi(tokens) if tokens else None

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not query.strip() or self.collection.count() == 0:
            return []
        query_vector = self.encoder.encode([query], normalize_embeddings=True).tolist()
        dense = self.collection.query(query_embeddings=query_vector,
                                      n_results=min(max(k * 4, k), self.collection.count()))
        dense_ids = dense["ids"][0]
        dense_docs = dense["documents"][0]
        dense_meta = dense["metadatas"][0]
        dense_dist = dense["distances"][0]
        candidates = {}
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(dense_ids, dense_docs, dense_meta, dense_dist), start=1
        ):
            candidates[cid] = {"id": cid, "text": doc, "metadata": meta,
                               "distance": float(dist), "dense_rank": rank}
        scores = defaultdict(float)
        for rank, cid in enumerate(dense_ids, start=1):
            scores[cid] += 1.0 / (60 + rank)
        if self._bm25 is None:
            self._rebuild_lexical_index()
        if self._bm25 is not None:
            lexical_scores = self._bm25.get_scores(query.lower().split())
            top = sorted(range(len(lexical_scores)),
                         key=lambda idx: lexical_scores[idx], reverse=True)[:k * 4]
            for rank, idx in enumerate(top, start=1):
                row = self._bm25_docs[idx]
                cid = row["id"]
                scores[cid] += 1.0 / (60 + rank)
                candidates.setdefault(cid, {**row, "distance": None})
        ranked = sorted(scores, key=scores.get, reverse=True)[:k]
        return [{**candidates[cid], "rrf_score": scores[cid]} for cid in ranked]
