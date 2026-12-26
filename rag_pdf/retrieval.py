from collections import defaultdict
import re

from rank_bm25 import BM25Okapi
import chromadb
from sentence_transformers import SentenceTransformer
from .config import settings


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").casefold())


class HybridRetriever:
    """Dense Chroma retrieval fused with BM25 using reciprocal-rank fusion.

    Dense candidates are filtered by cosine similarity. A lexical-only candidate
    is also allowed when BM25 has a positive match; previously these candidates
    were silently discarded because they had no dense similarity field.
    """

    def __init__(self, persist_dir: str | None = None, model_name: str | None = None,
                 similarity_threshold: float | None = None):
        self.client = chromadb.PersistentClient(path=persist_dir or settings.chroma_dir)
        self.collection = self.client.get_or_create_collection(
            "pdf_evidence", metadata={"hnsw:space": "cosine"}
        )
        self.encoder = SentenceTransformer(model_name or settings.embedding_model)
        self.similarity_threshold = (
            settings.similarity_threshold if similarity_threshold is None
            else float(similarity_threshold)
        )
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        self._bm25 = None
        self._bm25_docs = []
        self._rebuild_lexical_index()

    def add_chunks(self, chunks) -> int:
        if not chunks:
            return 0
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [{"source": c.source, "page": c.page, "section": getattr(c, "section", "")} for c in chunks]
        vectors = self.encoder.encode(docs, normalize_embeddings=True).tolist()
        self.collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)
        self._rebuild_lexical_index()
        return len(chunks)

    def list_documents(self) -> list[dict]:
        records = self.collection.get(include=["metadatas"])
        counts = {}
        for metadata in records.get("metadatas") or []:
            source = (metadata or {}).get("source", "Unknown")
            counts[source] = counts.get(source, 0) + 1
        return [{"source": name, "chunks": count} for name, count in sorted(counts.items())]

    def delete_document(self, source: str) -> int:
        records = self.collection.get(where={"source": source}, include=["metadatas"])
        ids = records.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
            self._rebuild_lexical_index()
        return len(ids)

    def reset(self) -> int:
        ids = self.collection.get(include=["metadatas"])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        self._rebuild_lexical_index()
        return len(ids)

    def _rebuild_lexical_index(self):
        records = self.collection.get(include=["documents", "metadatas"])
        self._bm25_docs = [
            {"id": i, "text": d, "metadata": m}
            for i, d, m in zip(records["ids"], records["documents"], records["metadatas"])
        ]
        tokens = [_tokens(row["text"]) for row in self._bm25_docs]
        self._bm25 = BM25Okapi(tokens) if tokens else None

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not query.strip() or k < 1 or self.collection.count() == 0:
            return []
        query_tokens = _tokens(query)
        if not query_tokens:
            return []
        query_vector = self.encoder.encode([query], normalize_embeddings=True).tolist()
        candidate_k = min(max(k * 6, k), self.collection.count())
        candidates, scores = {}, defaultdict(float)

        dense = self.collection.query(query_embeddings=query_vector, n_results=candidate_k)
        for rank, (cid, doc, meta, dist) in enumerate(zip(
            dense["ids"][0], dense["documents"][0], dense["metadatas"][0], dense["distances"][0]
        ), start=1):
            similarity = max(-1.0, min(1.0, 1.0 - float(dist)))
            candidates[cid] = {
                "id": cid, "text": doc, "metadata": meta, "distance": float(dist),
                "similarity": similarity, "dense_rank": rank, "bm25_score": 0.0
            }
            scores[cid] += 1.0 / (60 + rank)

        if self._bm25 is not None:
            lexical_scores = self._bm25.get_scores(query_tokens)
            top = sorted(range(len(lexical_scores)), key=lambda idx: lexical_scores[idx], reverse=True)[:candidate_k]
            lexical_rank = 0
            for idx in top:
                lexical_score = float(lexical_scores[idx])
                if lexical_score <= 0:
                    continue
                lexical_rank += 1
                row = self._bm25_docs[idx]
                cid = row["id"]
                if cid not in candidates:
                    candidates[cid] = {
                        **row, "distance": None, "similarity": None,
                        "dense_rank": None, "bm25_score": lexical_score
                    }
                else:
                    candidates[cid]["bm25_score"] = lexical_score
                scores[cid] += 1.0 / (60 + lexical_rank)

        eligible = []
        for cid, item in candidates.items():
            dense_match = item["similarity"] is not None and item["similarity"] >= self.similarity_threshold
            lexical_match = item["bm25_score"] > 0
            if dense_match or lexical_match:
                eligible.append(cid)

        ranked = sorted(eligible, key=scores.get, reverse=True)[:k]
        return [{**candidates[cid], "rrf_score": scores[cid]} for cid in ranked]
