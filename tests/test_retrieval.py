import sys
import types

# The retrieval unit test uses a fake collection/encoder, so heavy ML packages
# are unnecessary in this test process.
for module_name in ("chromadb", "sentence_transformers", "rank_bm25"):
    try:
        __import__(module_name)
    except ImportError:
        sys.modules[module_name] = types.ModuleType(module_name)
if "rank_bm25" in sys.modules and not hasattr(sys.modules["rank_bm25"], "BM25Okapi"):
    sys.modules["rank_bm25"].BM25Okapi = object
if "sentence_transformers" in sys.modules and not hasattr(sys.modules["sentence_transformers"], "SentenceTransformer"):
    sys.modules["sentence_transformers"].SentenceTransformer = object

from rag_pdf.retrieval import HybridRetriever


class FakeCollection:
    def count(self):
        return 1

    def query(self, **kwargs):
        return {
            "ids": [["chunk-1"]],
            "documents": [["A text about unrelated material"]],
            "metadatas": [[{"source": "notes.pdf", "page": 1}]],
            "distances": [[1.1]],  # cosine similarity is below configured threshold
        }


class FakeVector(list):
    def tolist(self):
        return list(self)


class FakeEncoder:
    def encode(self, *args, **kwargs):
        return FakeVector([[0.1, 0.2, 0.3]])


class FakeBM25:
    def get_scores(self, tokens):
        return [4.2]


def test_positive_bm25_candidate_survives_dense_similarity_threshold():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.collection = FakeCollection()
    retriever.encoder = FakeEncoder()
    retriever.similarity_threshold = 0.25
    retriever._bm25 = FakeBM25()
    retriever._bm25_docs = [{
        "id": "chunk-lexical",
        "text": "Exact keyword phrase in document",
        "metadata": {"source": "notes.pdf", "page": 2},
    }]
    results = retriever.search("keyword phrase", k=3)
    assert len(results) == 1
    assert results[0]["id"] == "chunk-lexical"
    assert results[0]["similarity"] is None
    assert results[0]["bm25_score"] > 0
